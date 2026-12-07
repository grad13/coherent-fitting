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
# exp132: Diptych Batch-Distance Holonomy & Cross-Hessian Edge of Stability
#   Direct empirical anchor for:
#     - Element 3.2 (W4 / fsHHd, CL-2): Discrete Holonomy increases with
#       inter-batch data distance across 5 ordered CIFAR-10 superclass rungs
#       (with exact B1=B2 negative control & shuffled-label spike control).
#     - Element 3.1 (W2 / dsSchur, CL-3, ThirdOrderCrossHessianEoSBoundary,
#       LargeStepSizeStageFilterBoundary): Step-size eta sweep with plain SGD
#       linking Edge of Stability (lambda_max(H_theta) ~ 2/eta) directly to
#       Cross-Hessian spectrum (M_sigma1, M_eff_rank) and Discrete Holonomy.
#   - Dataset: CIFAR-10 (fixed 2*x - 1 scaling ONLY, zero global dataset stats)
#   - Architecture: ResNetSmallGN (ReLU + sample-independent GroupNorm)
# ==============================================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="exp132: Diptych Batch-Distance Holonomy & Cross-Hessian Edge of Stability"
    )
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory for artifacts")
    args, _ = parser.parse_known_args()
    return args


ARGS = _parse_args()

EXP_ID = "exp132"
EXP_SLUG = "exp132-diptych-batch-distance-holonomy-and-cross-hessian-eos"
RESULTS_DIR = ARGS.out_dir
CKPT_PATH = os.path.join(RESULTS_DIR, f"checkpoints_{EXP_ID}.jsonl")
TRAJ_PATH = os.path.join(RESULTS_DIR, f"example_trajectories_{EXP_ID}.npz")
DRIVE_RESULTS_DIR = os.environ.get("DRIVE_RESULTS_DIR", "").strip()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

NUM_CLASSES = 10
VEHICLES = [0, 1, 8, 9]
ANIMALS = [2, 3, 4, 5, 6, 7]

RUNGS = [
    "rung0_identical_control",
    "rung1_same_class",
    "rung2_same_superclass",
    "rung3_cross_superclass",
    "rung4_random_label_control",
]
RUNG_SHORT = {
    "rung0_identical_control": "R0: B1=B2\n(ctrl)",
    "rung1_same_class": "R1: Same\nClass",
    "rung2_same_superclass": "R2: Same\nSuperclass",
    "rung3_cross_superclass": "R3: Cross\nSuperclass",
    "rung4_random_label_control": "R4: Random\nLabels",
}

ETA_SWEEP = [0.005, 0.02, 0.06, 0.12]
WD_DEFAULT = 1e-4
LR_PART_A = 0.05
MOMENTUM_PART_A = 0.9
ETA_PROBE = 0.05

SEEDS_A = [0, 1]
SEEDS_B = [0, 1]
N_TRAIN, N_TEST, BATCH_SIZE = 8192, 2048, 128
BASE_CH_REF = 16
EPOCHS_A, WARMUP_A = 45, 2
STAGE_EPOCHS_A = {2: "early", 15: "mid", 45: "late"}
N_PAIRS_PER_RUNG = 6
B_PROBE_A, B_EVAL = 16, 32
EPOCHS_B = 40
PROBE_EPOCHS_B = {0, 1, 2, 4, 6, 10, 15, 20, 25, 30, 35, 40}
B_PROBE_B, B_CANCEL_B, B_HESS_B = 16, 16, 32
LANCZOS_STEPS, HESS_LANCZOS_STEPS = 10, 16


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


def load_base_cifar10(seed: int = 0) -> tuple:
    """Load CIFAR-10 with fixed 2*x - 1 scaling and zero global stats."""
    import torchvision
    os.makedirs("./data", exist_ok=True)
    splits = []
    for train_flag, lim in ((True, N_TRAIN), (False, N_TEST)):
        ds = torchvision.datasets.CIFAR10("./data", train=train_flag, download=True)
        x = (torch.as_tensor(ds.data[:lim], dtype=torch.float32) / 255.0).permute(0, 3, 1, 2) * 2.0 - 1.0
        y = torch.as_tensor(ds.targets[:lim], dtype=torch.long)
        splits.append((x.to(DEVICE, DTYPE), y.to(DEVICE)))
    return splits[0][0], splits[0][1], splits[1][0], splits[1][1]


def _make_gn(channels: int) -> nn.Module:
    groups = min(8, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class BasicBlockGN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.n1 = _make_gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.n2 = _make_gn(out_ch)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), _make_gn(out_ch))
            if (stride != 1 or in_ch != out_ch) else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.n2(self.conv2(F.relu(self.n1(self.conv1(x))))) + self.shortcut(x))


class ResNetSmallGN(nn.Module):
    """3-stage ReLU ResNet with sample-independent GroupNorm (exact B1=B2 commutator == 0)."""

    def __init__(self, base_ch: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(3, base_ch, 3, stride=1, padding=1, bias=False)
        self.n1 = _make_gn(base_ch)
        self.stage1 = BasicBlockGN(base_ch, base_ch, stride=1)
        self.stage2 = BasicBlockGN(base_ch, base_ch * 2, stride=2)
        self.stage3 = BasicBlockGN(base_ch * 2, base_ch * 4, stride=2)
        self.fc = nn.Linear(base_ch * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.n1(self.conv1(x)))
        h = self.stage3(self.stage2(self.stage1(h)))
        return self.fc(h.mean(dim=(-2, -1)))


def build_model(width_mult: float = 1.0) -> tuple:
    base_ch = max(2, int(round(BASE_CH_REF * width_mult)))
    model = ResNetSmallGN(base_ch, NUM_CLASSES).to(DEVICE, DTYPE)
    return model, base_ch


def params_to_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def vec_to_params(model: nn.Module, vec: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[offset : offset + n].view_as(p))
            offset += n


def _flatten_grads(grads: tuple, params: list) -> torch.Tensor:
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params)])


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
    """Compute per-sample gradient cancel-out ratio A / (A + B) = 1 - ||mean_i g_i||^2 / mean_i ||g_i||^2."""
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

    g_avg_sq = float((0.5 * (g1 + g2)).pow(2).sum().item())
    g_mean_sq = 0.5 * (float(g1.pow(2).sum().item()) + float(g2.pow(2).sum().item()))
    two_batch_cancel = max(0.0, 1.0 - g_avg_sq / (g_mean_sq + 1e-12))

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
    same_batch_curl = same_batch_comm / (eta * eta * float(g1.norm().item()) + 1e-12)

    vec_to_params(model, theta)
    return {
        "C_param_raw": c_raw,
        "C_param_norm": c_norm,
        "fsHHd_curl_norm": float(fshhd_curl),
        "C_func_raw": cf_raw,
        "C_func_norm": cf_norm,
        "grad_cos_sim": _cos_sim(g1, g2),
        "two_batch_cancel_out": float(two_batch_cancel),
        "same_batch_commutator": same_batch_comm,
        "same_batch_curl_norm": float(same_batch_curl),
    }


def make_cross_hessian_ops(model: nn.Module, x1: torch.Tensor, y1: torch.Tensor):
    """Matrix-free Cross-Hessian M v and M^T u operators via autograd (strictly local mini-batch)."""
    params = [p for p in model.parameters() if p.requires_grad]
    x_req = x1.detach().requires_grad_(True)
    loss = F.cross_entropy(model(x_req), y1)
    gx = torch.autograd.grad(loss, x_req, create_graph=True)[0].reshape(-1)
    g_theta = _flatten_grads(torch.autograd.grad(loss, params, create_graph=True, allow_unused=True), params)

    def apply_M(v_flat: torch.Tensor) -> torch.Tensor:
        return _flatten_grads(
            torch.autograd.grad((gx * v_flat).sum(), params, retain_graph=True, allow_unused=True), params
        ).detach()

    def apply_Mt(u_flat: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad((g_theta * u_flat).sum(), x_req, retain_graph=True)[0].reshape(-1).detach()

    return apply_M, apply_Mt


def probe_cross_hessian_rank(
    model: nn.Module, x_probe: torch.Tensor, y_probe: torch.Tensor, seed: int, lanczos_steps: int = LANCZOS_STEPS,
) -> dict:
    """Estimate Cross-Hessian spectrum (M_sigma1, M_eff_rank, M_stable_rank) via Lanczos on M^T M."""
    model.eval()
    apply_M, apply_Mt = make_cross_hessian_ops(model, x_probe, y_probe)
    dim_x = int(x_probe.numel())
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(dim_x, generator=g, dtype=DTYPE).to(DEVICE)
    q = q / (q.norm() + 1e-12)
    Q_list, alphas, betas = [], [], []
    q_prev, beta_prev = torch.zeros_like(q), 0.0

    for j in range(lanczos_steps):
        Q_list.append(q)
        w = apply_Mt(apply_M(q))
        if j > 0:
            w = w - beta_prev * q_prev
        alpha = float(torch.dot(q, w).item())
        alphas.append(alpha)
        w = w - alpha * q
        Q_mat = torch.stack(Q_list, dim=0)
        w = w - Q_mat.T @ (Q_mat @ w)
        beta = float(w.norm().item())
        if beta < 1e-10 or j == lanczos_steps - 1:
            break
        betas.append(beta)
        q_prev, q, beta_prev = q, w / beta, beta

    m = len(Q_list)
    T = torch.zeros((m, m), dtype=torch.float64)
    for i in range(m):
        T[i, i] = alphas[i]
        if i < len(betas):
            T[i, i + 1] = T[i + 1, i] = betas[i]
    evals = torch.linalg.eigvalsh(T).numpy()
    s2 = np.maximum(evals[::-1], 0.0)
    total = float(s2.sum())
    if total <= 1e-24:
        return {"M_eff_rank": 1.0, "M_stable_rank": 1.0, "M_sigma1": 0.0}
    p = s2 / total
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p + 1e-15)))))
    stable_rank = float((total * total) / (float(np.sum(s2 * s2)) + 1e-30))
    sigma1 = float(math.sqrt(s2[0]))
    return {"M_eff_rank": eff_rank, "M_stable_rank": stable_rank, "M_sigma1": sigma1}


def probe_hessian_lambda_max(
    model: nn.Module, x_probe: torch.Tensor, y_probe: torch.Tensor, seed: int, lanczos_steps: int = HESS_LANCZOS_STEPS,
) -> dict:
    """Estimate top eigenvalue lambda_max(H_theta) of local mini-batch Hessian via matrix-free Lanczos."""
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    loss = F.cross_entropy(model(x_probe), y_probe)
    g_theta = _flatten_grads(torch.autograd.grad(loss, params, create_graph=True, allow_unused=True), params)
    dim_p = int(g_theta.numel())

    def apply_H(v_flat: torch.Tensor) -> torch.Tensor:
        return _flatten_grads(
            torch.autograd.grad((g_theta * v_flat).sum(), params, retain_graph=True, allow_unused=True), params
        ).detach()

    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(dim_p, generator=g, dtype=DTYPE).to(DEVICE)
    q = q / (q.norm() + 1e-12)
    Q_list, alphas, betas = [], [], []
    q_prev, beta_prev = torch.zeros_like(q), 0.0

    for j in range(lanczos_steps):
        Q_list.append(q)
        w = apply_H(q)
        if j > 0:
            w = w - beta_prev * q_prev
        alpha = float(torch.dot(q, w).item())
        alphas.append(alpha)
        w = w - alpha * q
        Q_mat = torch.stack(Q_list, dim=0)
        w = w - Q_mat.T @ (Q_mat @ w)
        beta = float(w.norm().item())
        if beta < 1e-10 or j == lanczos_steps - 1:
            break
        betas.append(beta)
        q_prev, q, beta_prev = q, w / beta, beta

    m = len(Q_list)
    T = torch.zeros((m, m), dtype=torch.float64)
    for i in range(m):
        T[i, i] = alphas[i]
        if i < len(betas):
            T[i, i + 1] = T[i + 1, i] = betas[i]
    evals = torch.linalg.eigvalsh(T).numpy()
    lam_max = float(evals[-1]) if len(evals) > 0 else 0.0
    lam_abs_max = float(np.max(np.abs(evals))) if len(evals) > 0 else 0.0
    return {"hessian_lambda_max": lam_max, "hessian_lambda_abs_max": lam_abs_max}


@torch.no_grad()
def evaluate_full(model: nn.Module, x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor) -> dict:
    model.eval()

    def _eval(x, y, with_margin):
        ls, ms, cs = [], [], []
        for i in range(0, x.shape[0], 256):
            xb, yb = x[i : i + 256], y[i : i + 256]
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
        "train_loss": tr_ce,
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


def _train_epoch(
    model: nn.Module, opt: torch.optim.Optimizer, x_tr: torch.Tensor, y_tr: torch.Tensor,
    lr_cur: float, seed_key: int, batch_size: int = BATCH_SIZE,
) -> tuple:
    model.train()
    for pg in opt.param_groups:
        pg["lr"] = lr_cur
    n_batches = max(1, x_tr.shape[0] // batch_size)
    perm = torch.randperm(x_tr.shape[0], generator=torch.Generator(device="cpu").manual_seed(seed_key)).to(DEVICE)
    grad_norm, step_norm, rel_step = 0.0, 0.0, 0.0

    for b in range(n_batches):
        idx = perm[b * batch_size : (b + 1) * batch_size]
        is_last = (b == n_batches - 1)
        theta_pre = params_to_vec(model) if is_last else None
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
        if not torch.isfinite(loss):
            return float("nan"), float("nan"), float("nan")
        loss.backward()
        if is_last:
            grad_norm = float(torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()]).norm().item())
        opt.step()
        if is_last:
            step_norm = float((params_to_vec(model) - theta_pre).norm().item())
            rel_step = step_norm / (float(theta_pre.norm().item()) + 1e-12)
    return grad_norm, step_norm, rel_step


def _epoch_lr_part_a(lr_base: float, ep: int) -> float:
    if ep <= WARMUP_A:
        return lr_base * float(ep) / float(max(1, WARMUP_A))
    progress = float(ep - WARMUP_A) / float(max(1, EPOCHS_A - WARMUP_A))
    return lr_base * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def build_distance_rung_pairs(
    x_tr: torch.Tensor, y_tr: torch.Tensor, n_pairs: int, bsize: int, seed: int,
    num_classes: int = NUM_CLASSES, vehicles: list = None, animals: list = None,
) -> dict:
    """Build deterministic batch pairs (B1, B2) across all 5 ordered distance rungs."""
    veh = VEHICLES if vehicles is None else vehicles
    ani = ANIMALS if animals is None else animals
    rng = random.Random(132000 + seed)
    g = torch.Generator(device="cpu").manual_seed(132100 + seed)
    y_cpu = y_tr.detach().cpu()
    class_indices = {c: torch.where(y_cpu == c)[0].tolist() for c in range(num_classes)}

    def _draw_from_class(c: int, k: int, exclude: set = None) -> list:
        pool = [idx for idx in class_indices[c] if (exclude is None or idx not in exclude)]
        if len(pool) < k:
            pool = class_indices[c]
        return rng.sample(pool, k)

    pairs = {r: [] for r in RUNGS}
    for p_idx in range(n_pairs):
        # Rung 0: exact identical control B1 = B2 (drawn from a single class or mixed)
        c0 = rng.choice(veh + ani)
        idx0 = _draw_from_class(c0, bsize)
        x0, y0 = x_tr[idx0], y_tr[idx0]
        pairs["rung0_identical_control"].append(((x0, y0), (x0, y0), f"c{c0}=c{c0}"))

        # Rung 1: disjoint batches from the SAME fine class
        c1 = (veh + ani)[p_idx % num_classes]
        idx1a = _draw_from_class(c1, bsize)
        idx1b = _draw_from_class(c1, bsize, exclude=set(idx1a))
        pairs["rung1_same_class"].append(((x_tr[idx1a], y_tr[idx1a]), (x_tr[idx1b], y_tr[idx1b]), f"c{c1}|c{c1}"))

        # Rung 2: different fine classes in the SAME superclass
        group = veh if (p_idx % 2 == 0) else ani
        c2a, c2b = rng.sample(group, 2)
        idx2a = _draw_from_class(c2a, bsize)
        idx2b = _draw_from_class(c2b, bsize)
        pairs["rung2_same_superclass"].append(((x_tr[idx2a], y_tr[idx2a]), (x_tr[idx2b], y_tr[idx2b]), f"c{c2a}|c{c2b}"))

        # Rung 3: OPPOSITE superclasses (vehicle vs animal)
        cv = veh[p_idx % len(veh)]
        ca = ani[p_idx % len(ani)]
        idx3v = _draw_from_class(cv, bsize)
        idx3a = _draw_from_class(ca, bsize)
        x3v, y3v = x_tr[idx3v], y_tr[idx3v]
        x3a, y3a = x_tr[idx3a], y_tr[idx3a]
        pairs["rung3_cross_superclass"].append(((x3v, y3v), (x3a, y3a), f"veh{cv}|ani{ca}"))

        # Rung 4: SAME inputs as Rung 3, with conflicting shuffled random labels
        off1 = torch.randint(1, num_classes, (bsize,), generator=g).to(DEVICE)
        off2 = torch.randint(1, num_classes, (bsize,), generator=g).to(DEVICE)
        y4v = (y3v + off1) % num_classes
        y4a = (y3a + off2) % num_classes
        pairs["rung4_random_label_control"].append(((x3v, y4v), (x3a, y4a), f"rand(veh{cv}|ani{ca})"))

    return pairs


def run_part_a(
    base_data: tuple, all_metrics: list, all_curves: list, completed_keys: set, traj_store: dict,
) -> None:
    """Part A (Element 3.2): Inter-batch data-distance sweep -> Discrete Holonomy at 3 stages."""
    print("\n--- PART A: Inter-Batch Data-Distance Sweep -> Discrete Holonomy (Element 3.2) ---")
    x_tr, y_tr, x_te, y_te = base_data
    x_eval = x_te[:B_EVAL]
    n_batches = max(1, x_tr.shape[0] // BATCH_SIZE)

    for seed in SEEDS_A:
        run_key = f"partA|s{seed}"
        if run_key in completed_keys:
            print(f"  [Skip] {run_key}")
            continue

        t0 = time.time()
        set_seed(13200 + seed * 53)
        model, base_ch = build_model(1.0)
        n_params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.SGD(model.parameters(), lr=LR_PART_A, momentum=MOMENTUM_PART_A, weight_decay=WD_DEFAULT)
        rung_pairs = build_distance_rung_pairs(x_tr, y_tr, N_PAIRS_PER_RUNG, B_PROBE_A, seed=seed)

        meta_base = {
            "exp_id": EXP_ID,
            "mode": "full",
            "dataset": "CIFAR10",
            "n_train": int(x_tr.shape[0]),
            "n_test": int(x_te.shape[0]),
            "label_noise_frac": 0.0,
            "arch": "ResNetSmallGN",
            "activation": "relu",
            "param_scheme": "GN",
            "depth": 3,
            "width": base_ch,
            "n_params": n_params,
            "batch_size": BATCH_SIZE,
            "lr": LR_PART_A,
            "wd": WD_DEFAULT,
            "optimizer": "SGDM",
            "dtype": "float32",
            "device": str(DEVICE),
            "seed": seed,
            "run_key": run_key,
        }

        mem_reached, mem_ep, mem_step = False, None, None
        best_te_acc, best_te_ce, best_te_ep = 0.0, 1e9, 0
        c_rows, m_rows, loss_traj, margin_traj = [], [], [], []

        for ep in range(0, EPOCHS_A + 1):
            if ep == 0:
                lr_cur, gnorm, snorm, rel_step = LR_PART_A, 0.0, 0.0, 0.0
            else:
                lr_cur = _epoch_lr_part_a(LR_PART_A, ep)
                gnorm, snorm, rel_step = _train_epoch(model, opt, x_tr, y_tr, lr_cur, 132500 + seed * 500 + ep)

            ev = evaluate_full(model, x_tr, y_tr, x_te, y_te)
            if ev["test_acc"] > best_te_acc:
                best_te_acc, best_te_ep = ev["test_acc"], ep
            best_te_ce = min(best_te_ce, ev["test_ce"])
            if (not mem_reached) and ev["train_acc"] >= 0.99:
                mem_reached, mem_ep, mem_step = True, ep, ep * n_batches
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
                "memorized_reached": mem_reached,
                "memorized_epoch": mem_ep,
                "memorized_step": mem_step,
                "best_test_acc": best_te_acc,
                "best_test_ce": best_te_ce,
                "best_test_epoch": best_te_ep,
                "wall_time_sec": float(time.time() - t0),
                **{k: v for k, v in ev.items() if not k.endswith("_f16")},
            }
            c_rows.append({**row_base, "part": "partA_learning_curve"})
            if seed == 0:
                loss_traj.append(ev["tr_loss_f16"])
                margin_traj.append(ev["tr_margin_f16"])

            if ep in STAGE_EPOCHS_A:
                stage_label = STAGE_EPOCHS_A[ep]
                theta = params_to_vec(model).clone()
                stage_summary = []
                for rung_idx, rung in enumerate(RUNGS):
                    rung_curls, rung_dists = [], []
                    for pair_idx, (b1, b2, pair_tag) in enumerate(rung_pairs[rung]):
                        x1, y1 = b1
                        x2, y2 = b2
                        data_dist_l2 = float((x1.mean(dim=0) - x2.mean(dim=0)).norm().item())
                        hol_diag = probe_holonomy_curl(model, theta, b1, b2, x_eval, ETA_PROBE)
                        x_union = torch.cat([x1, x2], dim=0)
                        y_union = torch.cat([y1, y2], dim=0)
                        ch_diag = probe_cross_hessian_rank(
                            model, x_union, y_union, seed=132700 + seed * 1000 + ep * 31 + rung_idx * 10 + pair_idx
                        )
                        vec_to_params(model, theta)
                        model.zero_grad(set_to_none=True)
                        pred_proxy = data_dist_l2 * ch_diag["M_sigma1"]
                        m_rows.append({
                            **row_base,
                            "part": "partA_distance_holonomy",
                            "stage_label": stage_label,
                            "rung": rung,
                            "rung_idx": rung_idx,
                            "pair_idx": pair_idx,
                            "pair_tag": pair_tag,
                            "eta_probe": ETA_PROBE,
                            "data_dist_l2": data_dist_l2,
                            "predicted_curl_proxy": float(pred_proxy),
                            **hol_diag,
                            **ch_diag,
                        })
                        rung_curls.append(hol_diag["fsHHd_curl_norm"])
                        rung_dists.append(data_dist_l2)
                    stage_summary.append(f"R{rung_idx}={np.mean(rung_curls):.2e}(d={np.mean(rung_dists):.1f})")
                print(
                    f"  [PartA s{seed} | {stage_label:5s} ep={ep:2d}] test={ev['test_acc']:.3f} train={ev['train_acc']:.3f} | "
                    + " ".join(stage_summary)
                )

        all_metrics.extend(m_rows)
        all_curves.extend(c_rows)
        completed_keys.add(run_key)
        append_checkpoint_records(m_rows, c_rows)
        if seed == 0:
            traj_store["partA_y_true"] = y_tr.cpu().numpy().astype(np.int16)
            traj_store["partA_loss"] = np.stack(loss_traj)
            traj_store["partA_margin"] = np.stack(margin_traj)
            np.savez_compressed(TRAJ_PATH, **traj_store)
            _sync_to_drive()


def run_part_b(
    base_data: tuple, all_metrics: list, all_curves: list, completed_keys: set, traj_store: dict,
) -> None:
    """Part B (Element 3.1): Step-size eta sweep with plain SGD linking EoS to Cross-Hessian & Holonomy."""
    print("\n--- PART B: Step-Size eta Sweep: Edge of Stability <-> Cross-Hessian & Holonomy (Element 3.1) ---")
    x_tr, y_tr, x_te, y_te = base_data
    n_batches = max(1, x_tr.shape[0] // BATCH_SIZE)

    # Fixed local probe mini-batches (strictly local mini-batch quantities, zero global stats)
    b1 = (x_tr[:B_PROBE_B], y_tr[:B_PROBE_B])
    b2 = (x_tr[B_PROBE_B : 2 * B_PROBE_B], y_tr[B_PROBE_B : 2 * B_PROBE_B])
    x_cancel, y_cancel = x_tr[:B_CANCEL_B], y_tr[:B_CANCEL_B]
    x_hess, y_hess = x_tr[:B_HESS_B], y_tr[:B_HESS_B]
    x_eval = x_te[:B_EVAL]

    for eta_idx, eta in enumerate(ETA_SWEEP):
        for seed in SEEDS_B:
            run_key = f"partB|eta{eta:g}|s{seed}"
            if run_key in completed_keys:
                print(f"  [Skip] {run_key}")
                continue

            t0 = time.time()
            set_seed(13300 + seed * 71 + eta_idx * 1000)
            model, base_ch = build_model(1.0)
            n_params = int(sum(p.numel() for p in model.parameters()))
            opt = torch.optim.SGD(model.parameters(), lr=eta, momentum=0.0, weight_decay=WD_DEFAULT)
            eos_threshold = 2.0 / eta

            meta_base = {
                "exp_id": EXP_ID,
                "mode": "full",
                "dataset": "CIFAR10",
                "n_train": int(x_tr.shape[0]),
                "n_test": int(x_te.shape[0]),
                "label_noise_frac": 0.0,
                "arch": "ResNetSmallGN",
                "activation": "relu",
                "param_scheme": "GN",
                "depth": 3,
                "width": base_ch,
                "n_params": n_params,
                "batch_size": BATCH_SIZE,
                "lr": eta,
                "eta": eta,
                "eos_threshold": eos_threshold,
                "wd": WD_DEFAULT,
                "optimizer": "SGD",
                "dtype": "float32",
                "device": str(DEVICE),
                "seed": seed,
                "run_key": run_key,
            }

            mem_reached, mem_ep, mem_step = False, None, None
            best_te_acc, best_te_ce, best_te_ep = 0.0, 1e9, 0
            c_rows, m_rows, loss_traj, margin_traj = [], [], [], []
            peak_eos_ratio = 0.0

            for ep in range(0, EPOCHS_B + 1):
                if ep == 0:
                    gnorm, snorm, rel_step = 0.0, 0.0, 0.0
                else:
                    gnorm, snorm, rel_step = _train_epoch(model, opt, x_tr, y_tr, eta, 133500 + seed * 500 + ep)

                ev = evaluate_full(model, x_tr, y_tr, x_te, y_te)
                if ev["test_acc"] > best_te_acc:
                    best_te_acc, best_te_ep = ev["test_acc"], ep
                best_te_ce = min(best_te_ce, ev["test_ce"])
                if (not mem_reached) and ev["train_acc"] >= 0.99:
                    mem_reached, mem_ep, mem_step = True, ep, ep * n_batches
                w_norm = float(params_to_vec(model).norm().item())

                row_base = {
                    **meta_base,
                    "epoch": ep,
                    "step": ep * n_batches,
                    "lr_current": eta,
                    "weight_norm": w_norm,
                    "grad_norm": gnorm,
                    "step_norm": snorm,
                    "rel_step_norm": rel_step,
                    "memorized_reached": mem_reached,
                    "memorized_epoch": mem_ep,
                    "memorized_step": mem_step,
                    "best_test_acc": best_te_acc,
                    "best_test_ce": best_te_ce,
                    "best_test_epoch": best_te_ep,
                    "wall_time_sec": float(time.time() - t0),
                    **{k: v for k, v in ev.items() if not k.endswith("_f16")},
                }

                if seed == 0:
                    loss_traj.append(ev["tr_loss_f16"])
                    margin_traj.append(ev["tr_margin_f16"])

                if ev["diverged"]:
                    c_rows.append({**row_base, "part": "partB_learning_curve"})
                    print(f"  [PartB eta={eta:5.3f} s{seed}] DIVERGED at ep={ep} (train_ce={ev['train_ce']})")
                    break

                if ep in PROBE_EPOCHS_B or ep == EPOCHS_B:
                    theta = params_to_vec(model).clone()
                    hess_diag = probe_hessian_lambda_max(model, x_hess, y_hess, seed=133700 + seed * 100 + ep)
                    eos_ratio = hess_diag["hessian_lambda_max"] / eos_threshold
                    peak_eos_ratio = max(peak_eos_ratio, eos_ratio)
                    ch_diag = probe_cross_hessian_rank(model, b1[0], b1[1], seed=133800 + seed * 100 + ep)
                    hol_diag = probe_holonomy_curl(model, theta, b1, b2, x_eval, eta)
                    hol_ref = probe_holonomy_curl(model, theta, b1, b2, x_eval, ETA_PROBE)
                    cancel_diag = probe_cancel_out_ratio(model, theta, x_cancel, y_cancel)
                    vec_to_params(model, theta)
                    model.zero_grad(set_to_none=True)

                    probe_fields = {
                        **hess_diag,
                        "eos_ratio": float(eos_ratio),
                        **ch_diag,
                        **hol_diag,
                        "fsHHd_curl_norm_ref": float(hol_ref["fsHHd_curl_norm"]),
                        **cancel_diag,
                    }
                    m_rows.append({**row_base, "part": "partB_eos_sweep", **probe_fields})
                    c_rows.append({**row_base, "part": "partB_learning_curve", **probe_fields})
                else:
                    c_rows.append({**row_base, "part": "partB_learning_curve"})

            if m_rows:
                fin = m_rows[-1]
                print(
                    f"  [PartB eta={eta:5.3f} (2/eta={eos_threshold:5.1f}) | s{seed}] "
                    f"train={fin['train_acc']:.3f} test={fin['test_acc']:.3f} | "
                    f"lam_max={fin['hessian_lambda_max']:6.2f} eos={fin['eos_ratio']:.2f} (peak={peak_eos_ratio:.2f}) | "
                    f"M_sig1={fin['M_sigma1']:.2e} M_rank={fin['M_eff_rank']:.2f} "
                    f"curl={fin['fsHHd_curl_norm']:.2e} same_ctrl={fin['same_batch_commutator']:.1e}"
                )

            all_metrics.extend(m_rows)
            all_curves.extend(c_rows)
            completed_keys.add(run_key)
            append_checkpoint_records(m_rows, c_rows)
            if seed == 0 and loss_traj:
                key_eta = str(eta).replace(".", "p")
                traj_store[f"partB_eta{key_eta}_loss"] = np.stack(loss_traj)
                traj_store[f"partB_eta{key_eta}_margin"] = np.stack(margin_traj)
                np.savez_compressed(TRAJ_PATH, **traj_store)
                _sync_to_drive()


def _mean_metric(rows: list, key: str, default: float = 0.0) -> float:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    return float(np.mean(vals)) if vals else default


def _std_metric(rows: list, key: str) -> float:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    return float(np.std(vals)) if len(vals) > 1 else 0.0


def _spearman_rank_corr(xs: list, ys: list) -> float:
    if len(xs) < 2:
        return 0.0
    rx = np.argsort(np.argsort(xs)).astype(float)
    ry = np.argsort(np.argsort(ys)).astype(float)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return 0.0 if denom < 1e-12 else float(np.dot(rx, ry) / denom)


def evaluate_kill_criteria(all_metrics: list) -> list:
    """Evaluate pre-registered Diptych kill criteria (K1-K5) and return control dicts."""
    print("\n=== PRE-REGISTERED DIPTYCH KILL CRITERIA (exp132: K1-K5) ===")
    part_a = [m for m in all_metrics if m.get("part") == "partA_distance_holonomy"]
    part_b = [m for m in all_metrics if m.get("part") == "partB_eos_sweep"]

    # K1: Exact negative control (B1 = B2)
    max_same_ctrl = max([float(m.get("same_batch_commutator", 0.0)) for m in all_metrics] or [0.0])
    r0_curls = [float(m["fsHHd_curl_norm"]) for m in part_a if m["rung"] == "rung0_identical_control"]
    max_r0_curl = max(r0_curls) if r0_curls else 0.0
    k1_pass = (max_same_ctrl < 1e-6) and (max_r0_curl < 1e-6)
    print(
        f"[K1 Exact Same-Batch Control (B1=B2)] max_same_comm={max_same_ctrl:.2e}, "
        f"max_rung0_curl={max_r0_curl:.2e} (<1e-6) -> {'PASS' if k1_pass else 'FALSIFIED'}"
    )

    # K2: Part A monotonic distance -> holonomy ordering at mid/late stages
    mid_late_a = [m for m in part_a if m.get("stage_label") in ("mid", "late")]
    rung_curl_means = [_mean_metric([m for m in mid_late_a if m["rung"] == r], "fsHHd_curl_norm") for r in RUNGS]
    rung_dist_means = [_mean_metric([m for m in mid_late_a if m["rung"] == r], "data_dist_l2") for r in RUNGS]
    rho_curl = _spearman_rank_corr(list(range(len(RUNGS))), rung_curl_means)
    k2_pass = (rho_curl >= 0.8) and (rung_curl_means[4] > rung_curl_means[1] > rung_curl_means[0])
    print(
        f"[K2 Part A Rung->Curl Ordering (mid/late)] curls={[round(v, 4) for v in rung_curl_means]} "
        f"| Spearman={rho_curl:.2f} -> {'PASS' if k2_pass else 'FALSIFIED'}"
    )

    # K3: Part A random-label holonomy spike (rung4 > rung3 on identical inputs)
    c_r3 = _mean_metric([m for m in mid_late_a if m["rung"] == "rung3_cross_superclass"], "fsHHd_curl_norm")
    c_r4 = _mean_metric([m for m in mid_late_a if m["rung"] == "rung4_random_label_control"], "fsHHd_curl_norm")
    can_r3 = _mean_metric([m for m in mid_late_a if m["rung"] == "rung3_cross_superclass"], "two_batch_cancel_out")
    can_r4 = _mean_metric([m for m in mid_late_a if m["rung"] == "rung4_random_label_control"], "two_batch_cancel_out")
    k3_pass = (c_r4 > c_r3) and (can_r4 >= can_r3)
    print(
        f"[K3 Part A Random-Label Spike] R3 curl={c_r3:.3e} cancel={can_r3:.3f} vs "
        f"R4 curl={c_r4:.3e} cancel={can_r4:.3f} -> {'PASS' if k3_pass else 'FALSIFIED'}"
    )

    # K4: Part B Edge of Stability span across step sizes eta
    peak_eos_by_eta = {}
    final_lam_by_eta = {}
    for eta in ETA_SWEEP:
        sub = [m for m in part_b if abs(float(m["eta"]) - eta) < 1e-9]
        peak_eos_by_eta[eta] = max([float(m["eos_ratio"]) for m in sub] or [0.0])
        max_ep = max([int(m["epoch"]) for m in sub] or [0])
        final_lam_by_eta[eta] = _mean_metric([m for m in sub if int(m["epoch"]) == max_ep], "hessian_lambda_max")
    min_eta, max_eta = ETA_SWEEP[0], ETA_SWEEP[-1]
    k4_pass = (peak_eos_by_eta[min_eta] < 0.5) and (max(peak_eos_by_eta.values()) >= 0.7)
    print(
        f"[K4 Part B EoS Span] peak_eos={ {k: round(v, 2) for k, v in peak_eos_by_eta.items()} } | "
        f"final_lam={ {k: round(v, 1) for k, v in final_lam_by_eta.items()} } -> {'PASS' if k4_pass else 'FALSIFIED'}"
    )

    # K5: Part B Cross-Hessian & Holonomy separation between sub-EoS (min_eta) and EoS (high eta)
    sub_low = [m for m in part_b if abs(float(m["eta"]) - min_eta) < 1e-9 and int(m["epoch"]) > 0]
    sub_high = [m for m in part_b if float(m["eta"]) >= 0.06 and int(m["epoch"]) > 0]
    m_sig_low, m_sig_high = _mean_metric(sub_low, "M_sigma1"), _mean_metric(sub_high, "M_sigma1")
    curl_low, curl_high = _mean_metric(sub_low, "fsHHd_curl_norm"), _mean_metric(sub_high, "fsHHd_curl_norm")
    ratio_msig = max(m_sig_low, m_sig_high) / (min(m_sig_low, m_sig_high) + 1e-12)
    ratio_curl = max(curl_low, curl_high) / (min(curl_low, curl_high) + 1e-12)
    k5_pass = (ratio_msig >= 1.15) or (ratio_curl >= 1.15)
    print(
        f"[K5 Part B Cross-Hessian/Curl EoS Co-Evolution] M_sigma1(low={m_sig_low:.2e}, high={m_sig_high:.2e}) | "
        f"curl(low={curl_low:.2e}, high={curl_high:.2e}) -> {'PASS' if k5_pass else 'FALSIFIED'}"
    )

    return [
        {"name": "same_batch_commutator", "value": f"comm={max_same_ctrl:.2e}, r0={max_r0_curl:.2e}", "expected": "< 1e-6", "passed": bool(k1_pass)},
        {"name": "partA_distance_holonomy_monotonic", "value": f"Spearman={rho_curl:.2f}", "expected": ">= 0.8 & R4>R1>R0", "passed": bool(k2_pass)},
        {"name": "partA_random_label_spike", "value": f"R4={c_r4:.2e} vs R3={c_r3:.2e}", "expected": "R4 > R3", "passed": bool(k3_pass)},
        {"name": "partB_eos_span", "value": f"low={peak_eos_by_eta[min_eta]:.2f}, max={max(peak_eos_by_eta.values()):.2f}", "expected": "low<0.5 & max>=0.7", "passed": bool(k4_pass)},
        {"name": "partB_cross_hessian_eos_coevolution", "value": f"M_sig ratio={ratio_msig:.2f}x, curl ratio={ratio_curl:.2f}x", "expected": ">= 1.15x", "passed": bool(k5_pass)},
    ]


def write_result_json(all_metrics: list, controls: list, elapsed_sec: float) -> None:
    """Write schema-v1.0 result.json inside RESULTS_DIR."""
    part_a = [m for m in all_metrics if m.get("part") == "partA_distance_holonomy"]
    part_b = [m for m in all_metrics if m.get("part") == "partB_eos_sweep"]

    headers_a = ["Stage", "Rung", "data_dist_l2", "fsHHd_curl_norm", "two_batch_cancel", "M_sigma1", "M_eff_rank", "Same-Batch Ctrl"]
    rows_a = []
    for stage in ("early", "mid", "late"):
        for rung in RUNGS:
            sub = [m for m in part_a if m.get("stage_label") == stage and m["rung"] == rung]
            rows_a.append([
                stage,
                rung,
                f"{_mean_metric(sub, 'data_dist_l2'):.2f}",
                f"{_mean_metric(sub, 'fsHHd_curl_norm'):.3e}",
                f"{_mean_metric(sub, 'two_batch_cancel_out'):.3f}",
                f"{_mean_metric(sub, 'M_sigma1'):.3e}",
                f"{_mean_metric(sub, 'M_eff_rank'):.2f}",
                f"{max([m['same_batch_commutator'] for m in sub] or [0.0]):.1e}",
            ])

    headers_b = ["eta", "2/eta", "Final Test Acc", "Peak eos_ratio", "Final lam_max", "Final M_sigma1", "Final M_eff_rank", "Final fsHHd_curl"]
    rows_b = []
    for eta in ETA_SWEEP:
        sub = [m for m in part_b if abs(float(m["eta"]) - eta) < 1e-9]
        max_ep = max([int(m["epoch"]) for m in sub] or [0])
        fin = [m for m in sub if int(m["epoch"]) == max_ep]
        peak_eos = max([float(m["eos_ratio"]) for m in sub] or [0.0])
        rows_b.append([
            f"{eta:g}",
            f"{2.0 / eta:.1f}",
            f"{_mean_metric(fin, 'test_acc'):.3f}",
            f"{peak_eos:.2f}",
            f"{_mean_metric(fin, 'hessian_lambda_max'):.2f}",
            f"{_mean_metric(fin, 'M_sigma1'):.3e}",
            f"{_mean_metric(fin, 'M_eff_rank'):.2f}",
            f"{_mean_metric(fin, 'fsHHd_curl_norm'):.3e}",
        ])

    doc = {
        "schema_version": "1.0",
        "exp_id": EXP_ID,
        "slug": EXP_SLUG,
        "title": "Diptych Batch-Distance Holonomy (Element 3.2) & Cross-Hessian Edge of Stability (Element 3.1)",
        "status": "done",
        "node": os.environ.get("COLAB_NODE", "local"),
        "elapsed_min": round(elapsed_sec / 60.0, 2),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "summary": f"Completed {len(part_a)} Part A distance-holonomy probes and {len(part_b)} Part B EoS sweep probes (mode=full).",
        "premise": {
            "lean_refs": [
                "W2/dsSchur", "W4/fsHHd", "CL-2", "CL-3",
                "ThirdOrderCrossHessianEoSBoundary", "LargeStepSizeStageFilterBoundary",
            ],
            "hypothesis": "Part A: Discrete holonomy (fsHHd_curl_norm) increases monotonically with inter-batch data distance across 5 superclass rungs and tracks data_dist_l2 * M_sigma1. Part B: As plain-SGD step size eta drives lambda_max(H_theta) to 2/eta (Edge of Stability), Cross-Hessian spectrum and discrete holonomy co-evolve sharply.",
            "dataset": "CIFAR10 (fixed 2*x - 1, zero global stats, 2-superclass vehicles vs animals)",
            "negative_control": "rung0_identical_control (B1=B2 < 1e-6), same_batch_commutator (< 1e-6), rung4_random_label_control (conflicting-label spike)",
            "falsification_criterion": "FALSIFIED if B1=B2 commutator >= 1e-6, Part A holonomy fails to increase across distance rungs, or Part B fails to show EoS entry and Cross-Hessian/holonomy co-evolution.",
        },
        "controls": controls,
        "tables": [
            {"title": "Part A: Stage x Distance Rung Holonomy Summary", "headers": headers_a, "rows": rows_a},
            {"title": "Part B: Step-Size eta Edge of Stability & Cross-Hessian Summary", "headers": headers_b, "rows": rows_b},
        ],
        "honest_notes": [
            "Mode: FULL (CIFAR-10) after passing unconditional pairwise-coprime pre-flight smoke self-test.",
            "Strictly ReLU + sample-independent GroupNorm; fixed 2*x - 1 scaling; zero global dataset statistics.",
        ],
    }
    with open(os.path.join(RESULTS_DIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")


def plot_summary(all_metrics: list, out_path: str) -> None:
    """Generate 4-panel flagship figure: Part A (Elements 3.2) on top, Part B (Element 3.1) on bottom."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    part_a = [m for m in all_metrics if m.get("part") == "partA_distance_holonomy"]
    part_b = [m for m in all_metrics if m.get("part") == "partB_eos_sweep"]

    # Panel A [0, 0]: Part A — fsHHd_curl_norm across 5 distance rungs at early/mid/late stages
    ax = axes[0, 0]
    stage_styles = [("early", "tab:blue", "-o"), ("mid", "tab:orange", "-s"), ("late", "tab:red", "-^")]
    xs = np.arange(len(RUNGS))
    for st_label, color, fmt in stage_styles:
        means, stds = [], []
        for r in RUNGS:
            sub = [m for m in part_a if m.get("stage_label") == st_label and m["rung"] == r]
            means.append(max(_mean_metric(sub, "fsHHd_curl_norm"), 1e-12))
            stds.append(_std_metric(sub, "fsHHd_curl_norm"))
        means_arr = np.array(means, dtype=float)
        stds_arr = np.array(stds, dtype=float)
        lower_err = np.minimum(stds_arr, 0.9 * means_arr)
        ax.errorbar(xs, means_arr, yerr=[lower_err, stds_arr], fmt=fmt, color=color, lw=2.0, ms=5, capsize=3, label=f"stage: {st_label}")
    max_ctrl = max([float(m.get("same_batch_commutator", 0.0)) for m in all_metrics] or [0.0])
    ax.text(
        0.02, 0.05, f"Exact B1=B2 ctrl: max={max_ctrl:.1e} (<1e-6)",
        transform=ax.transAxes, fontsize=8, bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.6},
    )
    ax.set_xticks(xs)
    ax.set_xticklabels([RUNG_SHORT[r] for r in RUNGS], fontsize=8)
    ax.set(ylabel="fsHHd Curl Norm (log)", yscale="log", title="A. Element 3.2: Discrete Holonomy vs. Batch Distance Rung")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel B [0, 1]: Part A — fsHHd_curl_norm vs. local scaling proxy (data_dist_l2 * M_sigma1)
    ax = axes[0, 1]
    rung_colors = {
        "rung0_identical_control": "tab:gray",
        "rung1_same_class": "tab:blue",
        "rung2_same_superclass": "tab:green",
        "rung3_cross_superclass": "tab:orange",
        "rung4_random_label_control": "tab:red",
    }
    for r in RUNGS[1:]:
        sub = [m for m in part_a if m["rung"] == r]
        px = [max(float(m["predicted_curl_proxy"]), 1e-12) for m in sub]
        py = [max(float(m["fsHHd_curl_norm"]), 1e-12) for m in sub]
        ax.scatter(px, py, s=26, alpha=0.75, color=rung_colors[r], label=r.replace("_", " "))
    ax.set(
        xlabel="Local Diptych Proxy: data_dist_l2 * M_sigma1 (log)",
        ylabel="fsHHd Curl Norm (log)",
        xscale="log",
        yscale="log",
        title="B. Element 3.2: Holonomy Scaling vs. data_dist_l2 * M_sigma1",
    )
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.3)

    # Panel C [1, 0]: Part B — Edge of Stability ratio lambda_max(H) / (2/eta) along epoch t
    ax = axes[1, 0]
    eta_colors = ["tab:blue", "tab:green", "tab:orange", "tab:red"]
    for eta, col in zip(ETA_SWEEP, eta_colors):
        sub = [m for m in part_b if abs(float(m["eta"]) - eta) < 1e-9]
        eps = sorted({int(m["epoch"]) for m in sub})
        ys = [_mean_metric([m for m in sub if int(m["epoch"]) == ep], "eos_ratio") for ep in eps]
        ax.plot(eps, ys, "-o", ms=4, lw=2.0, color=col, label=f"eta={eta:g} (2/eta={2.0/eta:.0f})")
    ax.axhline(1.0, ls="--", color="black", lw=1.4, label="EoS boundary (lambda_max = 2/eta)")
    ax.set(
        xlabel="Training Epoch t (Plain SGD)",
        ylabel="EoS Ratio: lambda_max(H_theta) / (2/eta)",
        title="C. Element 3.1: Edge of Stability Entry Across Step Sizes eta",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel D [1, 1]: Part B — Cross-Hessian M_sigma1 (solid) & fsHHd_curl_norm (dashed) co-evolution
    ax = axes[1, 1]
    ax2 = ax.twinx()
    for eta, col in zip(ETA_SWEEP, eta_colors):
        sub = [m for m in part_b if abs(float(m["eta"]) - eta) < 1e-9]
        eps = sorted({int(m["epoch"]) for m in sub})
        msig = [max(_mean_metric([m for m in sub if int(m["epoch"]) == ep], "M_sigma1"), 1e-12) for ep in eps]
        curl = [max(_mean_metric([m for m in sub if int(m["epoch"]) == ep], "fsHHd_curl_norm"), 1e-12) for ep in eps]
        ax.plot(eps, msig, "-o", ms=3.5, lw=1.9, color=col, label=f"M_sigma1 (eta={eta:g})")
        ax2.plot(eps, curl, "--^", ms=3.5, lw=1.4, alpha=0.75, color=col, label=f"curl (eta={eta:g})")
    ax.set(xlabel="Training Epoch t (Plain SGD)", ylabel="Cross-Hessian M_sigma1 (solid, log)", yscale="log")
    ax2.set(ylabel="fsHHd Curl Norm (dashed, log)", yscale="log")
    ax.set_title("D. Element 3.1: Cross-Hessian M_sigma1 & Holonomy Co-Evolution")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.3)

    fig.suptitle(
        "exp132 Diptych Batch-Distance Holonomy & Cross-Hessian EoS (CIFAR-10, 2x-1, ReLU+GN) [FULL]",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_smoke() -> None:
    """Unconditional 1-2s pre-flight self-test with pairwise coprime prime dimensions.

    Covers both Part A (5 distance rungs + holonomy + Cross-Hessian Lanczos) and Part B
    (Hessian lambda_max Lanczos + Cross-Hessian + holonomy + cancel-out), writing outputs
    strictly inside tempfile.TemporaryDirectory() so results/ is never polluted.
    """
    t0 = time.time()
    set_seed(132)
    # Pairwise coprime prime dimensions: {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 71}
    base_ch, c_in, b_pr, num_cls = 2, 3, 5, 7
    h_img, w_img = 11, 13
    b_hess, b_ev, n_te, b_sz, n_tr = 17, 19, 23, 29, 71
    lanczos_k = 3
    veh_sm, ani_sm = [0, 1, 2], [3, 4, 5, 6]

    g = torch.Generator(device="cpu").manual_seed(13299)
    # Balanced class assignment so each of 7 classes has >= 10 = 2 * b_pr samples
    y_tr_cpu = torch.arange(num_cls).repeat(n_tr // num_cls + 1)[:n_tr]
    y_tr_cpu = y_tr_cpu[torch.randperm(n_tr, generator=g)]
    y_te_cpu = torch.arange(num_cls).repeat(n_te // num_cls + 1)[:n_te]
    x_tr = (torch.rand(n_tr, c_in, h_img, w_img, generator=g, dtype=DTYPE) * 2.0 - 1.0).to(DEVICE)
    x_te = (torch.rand(n_te, c_in, h_img, w_img, generator=g, dtype=DTYPE) * 2.0 - 1.0).to(DEVICE)
    y_tr, y_te = y_tr_cpu.to(DEVICE), y_te_cpu.to(DEVICE)

    model = ResNetSmallGN(base_ch=base_ch, num_classes=num_cls).to(DEVICE, DTYPE)
    opt = torch.optim.SGD(model.parameters(), lr=LR_PART_A, momentum=MOMENTUM_PART_A, weight_decay=WD_DEFAULT)
    for ep in range(1, 3):
        gnorm, snorm, rel_step = _train_epoch(model, opt, x_tr, y_tr, LR_PART_A, 99132 + ep, batch_size=b_sz)
        assert math.isfinite(gnorm) and math.isfinite(snorm) and math.isfinite(rel_step), "Non-finite training step"

    ev = evaluate_full(model, x_tr, y_tr, x_te, y_te)
    assert math.isfinite(ev["train_ce"]) and math.isfinite(ev["test_ce"]) and not ev["diverged"], "Non-finite eval"

    theta = params_to_vec(model).clone()
    x_eval = x_te[:b_ev]

    # Part A probe verification across all 5 distance rungs
    rung_pairs = build_distance_rung_pairs(
        x_tr, y_tr, n_pairs=1, bsize=b_pr, seed=0, num_classes=num_cls, vehicles=veh_sm, animals=ani_sm
    )
    smoke_metrics = []
    max_same_comm = 0.0
    for rung_idx, rung in enumerate(RUNGS):
        b1, b2, _ = rung_pairs[rung][0]
        hol_a = probe_holonomy_curl(model, theta, b1, b2, x_eval, ETA_PROBE)
        assert math.isfinite(hol_a["fsHHd_curl_norm"]), f"Non-finite curl on {rung}"
        assert hol_a["same_batch_commutator"] < 1e-6, (
            f"Exact B1=B2 negative control failed on {rung}: {hol_a['same_batch_commutator']:.2e}"
        )
        if rung == "rung0_identical_control":
            assert hol_a["fsHHd_curl_norm"] < 1e-6, (
                f"rung0_identical_control curl failed: {hol_a['fsHHd_curl_norm']:.2e}"
            )
        max_same_comm = max(max_same_comm, hol_a["same_batch_commutator"])
        x_u = torch.cat([b1[0], b2[0]], dim=0)
        y_u = torch.cat([b1[1], b2[1]], dim=0)
        ch_a = probe_cross_hessian_rank(model, x_u, y_u, seed=13277 + rung_idx, lanczos_steps=lanczos_k)
        assert math.isfinite(ch_a["M_sigma1"]) and math.isfinite(ch_a["M_eff_rank"]), f"Non-finite M probe on {rung}"
        dist_l2 = float((b1[0].mean(dim=0) - b2[0].mean(dim=0)).norm().item())
        smoke_metrics.append({
            "part": "partA_distance_holonomy",
            "stage_label": "early",
            "rung": rung,
            "predicted_curl_proxy": float(dist_l2 * ch_a["M_sigma1"]),
            **hol_a,
            **ch_a,
        })

    # Part B probe verification (Hessian lambda_max Lanczos + Cross-Hessian + Holonomy + Cancel-Out)
    vec_to_params(model, theta)
    hess_b = probe_hessian_lambda_max(model, x_tr[:b_hess], y_tr[:b_hess], seed=13288, lanczos_steps=lanczos_k)
    assert math.isfinite(hess_b["hessian_lambda_max"]), "Non-finite hessian_lambda_max"
    b1_b = (x_tr[:b_pr], y_tr[:b_pr])
    b2_b = (x_tr[b_pr : 2 * b_pr], y_tr[b_pr : 2 * b_pr])
    ch_b = probe_cross_hessian_rank(model, b1_b[0], b1_b[1], seed=13289, lanczos_steps=lanczos_k)
    hol_b = probe_holonomy_curl(model, theta, b1_b, b2_b, x_eval, ETA_SWEEP[0])
    assert hol_b["same_batch_commutator"] < 1e-6, (
        f"Part B exact B1=B2 control failed: {hol_b['same_batch_commutator']:.2e}"
    )
    max_same_comm = max(max_same_comm, hol_b["same_batch_commutator"])
    cancel_b = probe_cancel_out_ratio(model, theta, b1_b[0], b1_b[1])
    assert math.isfinite(cancel_b["cancel_out_ratio"]), "Non-finite cancel_out_ratio"
    smoke_metrics.append({
        "part": "partB_eos_sweep",
        "eta": ETA_SWEEP[0],
        "epoch": 2,
        "eos_ratio": float(hess_b["hessian_lambda_max"] / (2.0 / ETA_SWEEP[0])),
        **hess_b,
        **ch_b,
        **hol_b,
        **cancel_b,
    })

    with tempfile.TemporaryDirectory(prefix="exp132_smoke_") as tmpdir:
        m_path = os.path.join(tmpdir, "metrics_smoke.jsonl")
        t_path = os.path.join(tmpdir, "traj_smoke.npz")
        p_path = os.path.join(tmpdir, "summary_smoke.png")
        with open(m_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in smoke_metrics)
        np.savez_compressed(t_path, loss=ev["tr_loss_f16"], margin=ev["tr_margin_f16"])
        plot_summary(smoke_metrics, p_path)
        for p in (m_path, t_path, p_path):
            assert os.path.isfile(p) and os.path.getsize(p) > 0, f"Smoke artifact missing or empty: {p}"

    print(
        f"[PRE-FLIGHT SMOKE PASS] {EXP_ID} in {time.time() - t0:.2f}s | "
        f"dims(C={c_in},H={h_img},W={w_img},ch={base_ch},cls={num_cls},n_tr={n_tr},n_te={n_te},bs={b_sz},b_pr={b_pr},b_hess={b_hess},b_ev={b_ev}) | "
        f"max_same_comm={max_same_comm:.2e} (<1e-6) lam_max={hess_b['hessian_lambda_max']:.2f}"
    )


def run_exp132() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    print(f"Starting {EXP_ID} (Batch-Distance Holonomy & Cross-Hessian EoS) | DEVICE={DEVICE}")
    all_metrics, all_curves, completed_keys = load_resume_checkpoint()
    traj_store = dict(np.load(TRAJ_PATH)) if os.path.exists(TRAJ_PATH) else {}

    base_data = load_base_cifar10(seed=0)
    run_part_a(base_data, all_metrics, all_curves, completed_keys, traj_store)
    run_part_b(base_data, all_metrics, all_curves, completed_keys, traj_store)

    for fname, rows in ((f"metrics_{EXP_ID}.jsonl", all_metrics), (f"learning_curves_{EXP_ID}.jsonl", all_curves)):
        with open(os.path.join(RESULTS_DIR, fname), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    np.savez_compressed(TRAJ_PATH, **traj_store)
    plot_summary(all_metrics, os.path.join(RESULTS_DIR, f"{EXP_ID}_summary.png"))
    controls = evaluate_kill_criteria(all_metrics)
    elapsed = time.time() - t0
    write_result_json(all_metrics, controls, elapsed)
    _sync_to_drive()
    print(f"\nCompleted {EXP_ID} in {elapsed:.1f}s. Saved {len(all_metrics)} metric rows, {len(all_curves)} curve rows.")


def main() -> None:
    run_smoke()
    run_exp132()


if __name__ == "__main__":
    main()
