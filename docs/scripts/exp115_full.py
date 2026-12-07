import json
import math
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.optimize import linear_sum_assignment
except Exception:
    linear_sum_assignment = None

# ==============================================================================
# exp115 (Stage 3 Adversarial — Skeptic Point 4):
#   Part A: 3-Segment Core-Retreat LMC vs. Three Iso-DOF 3-Segment Negative Controls
#           (linear_1seg, perm_aligned_1seg, core_retreat_3seg, shrink_origin_3seg,
#            rand_subspace_3seg, rand_waypoint_3seg) across T1_peak, T1_to_T2_mid, T2_final
#           on CIFAR100 (Clean, Noise20, Shuffled_100) with ResNet18_GN (ReLU).
#   Part B: SWA Asymmetric Valley (K checkpoints averaged at T1 vs post-T2 vs Shuffled)
#           measuring test_acc gain, margin_p10 shift, and C_param_norm drop.
# Scale: Stage 3 (Adversarial) | Pre-registered Kill Criteria K1-K4
# ==============================================================================

FAST_SMOKE = False  # Top-level toggle (<10s zero-download synthetic smoke check)

EXP_ID = "exp115"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
CKPT_PATH = os.path.join(RESULTS_DIR, f"checkpoints_{EXP_ID}.jsonl")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

if FAST_SMOKE:
    SEED_PAIRS = [(0, 1)]
    MODES = ["Clean", "Noise20", "Shuffled_100"]
    N_TRAIN = 64
    N_TEST = 32
    BATCH_SIZE = 16
    RESNET_BASE = 8
    EPOCHS = 4
    T1_WINDOW = 2
    SWA_K = 2
    EVAL_POINTS_1SEG = 5
    EVAL_POINTS_PER_SEG = 3
    CORE_RANK_FRAC = 0.25
else:
    SEED_PAIRS = [(0, 1), (2, 3)]
    MODES = ["Clean", "Noise20", "Shuffled_100"]
    N_TRAIN = 16384
    N_TEST = 4096
    BATCH_SIZE = 128
    RESNET_BASE = 64
    EPOCHS = 36
    T1_WINDOW = 14
    SWA_K = 5
    EVAL_POINTS_1SEG = 9
    EVAL_POINTS_PER_SEG = 5
    CORE_RANK_FRAC = 0.25

LR = 0.08
WD = 5e-4
NOISE_FRAC = 0.20


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_resume_checkpoint():
    all_metrics, all_curves, completed_keys = [], [], set()
    if FAST_SMOKE or not os.path.exists(CKPT_PATH):
        return all_metrics, all_curves, completed_keys
    with open(CKPT_PATH, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rtype = rec.pop("record_type", None)
            if rtype == "metric":
                all_metrics.append(rec)
                if "run_key" in rec:
                    completed_keys.add(rec["run_key"])
            elif rtype == "curve":
                all_curves.append(rec)
    print(
        f"[Resume] Loaded {len(all_metrics)} metrics, {len(all_curves)} curves "
        f"({len(completed_keys)} completed keys) from {CKPT_PATH}"
    )
    return all_metrics, all_curves, completed_keys


def append_checkpoint_records(metric_rows: list, curve_rows: list) -> None:
    if FAST_SMOKE:
        return
    with open(CKPT_PATH, "a") as f:
        for r in curve_rows:
            rec = dict(r)
            rec["record_type"] = "curve"
            f.write(json.dumps(rec) + "\n")
        for r in metric_rows:
            rec = dict(r)
            rec["record_type"] = "metric"
            f.write(json.dumps(rec) + "\n")
        f.flush()


def load_cifar100(seed: int = 0):
    """Fixed 2*x - 1 scaling; zero global dataset statistics."""
    num_classes = 100
    if FAST_SMOKE:
        g = torch.Generator().manual_seed(1150 + seed)
        x_tr = torch.randn(N_TRAIN, 3, 32, 32, generator=g) * 0.5
        y_tr = torch.randint(0, num_classes, (N_TRAIN,), generator=g)
        x_te = torch.randn(N_TEST, 3, 32, 32, generator=g) * 0.5
        y_te = torch.randint(0, num_classes, (N_TEST,), generator=g)
        return x_tr.to(DEVICE, DTYPE), y_tr.to(DEVICE), x_te.to(DEVICE, DTYPE), y_te.to(DEVICE), num_classes

    import torchvision

    data_root = "./data"
    os.makedirs(data_root, exist_ok=True)
    ds_tr = torchvision.datasets.CIFAR100(data_root, train=True, download=True)
    ds_te = torchvision.datasets.CIFAR100(data_root, train=False, download=True)

    x_tr = torch.tensor(ds_tr.data[:N_TRAIN], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    x_tr = x_tr * 2.0 - 1.0
    y_tr = torch.tensor(ds_tr.targets[:N_TRAIN], dtype=torch.long)

    x_te = torch.tensor(ds_te.data[:N_TEST], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    x_te = x_te * 2.0 - 1.0
    y_te = torch.tensor(ds_te.targets[:N_TEST], dtype=torch.long)
    return x_tr.to(DEVICE, DTYPE), y_tr.to(DEVICE), x_te.to(DEVICE, DTYPE), y_te.to(DEVICE), num_classes


def corrupt_labels(y: torch.Tensor, num_classes: int, frac: float, seed: int):
    n = y.shape[0]
    g = torch.Generator(device="cpu").manual_seed(11500 + seed)
    if frac <= 0.0:
        return y.clone(), torch.zeros(n, dtype=torch.bool, device=y.device)
    if frac >= 1.0:
        y_shuf = torch.randint(0, num_classes, (n,), generator=g).to(y.device)
        return y_shuf, torch.ones(n, dtype=torch.bool, device=y.device)
    n_corrupt = int(round(n * frac))
    perm = torch.randperm(n, generator=g)
    idx = perm[:n_corrupt].to(y.device)
    is_noisy = torch.zeros(n, dtype=torch.bool, device=y.device)
    is_noisy[idx] = True
    y_new = y.clone()
    shifts = torch.randint(1, num_classes, (n_corrupt,), generator=g).to(y.device)
    y_new[idx] = (y[idx] + shifts) % num_classes
    return y_new, is_noisy


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    flip_mask = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)
    x_pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (1,), device=x.device).item()
    dx = torch.randint(0, 9, (1,), device=x.device).item()
    return x_pad[:, :, dy : dy + h, dx : dx + w]


def _make_gn(channels: int) -> nn.Module:
    groups = min(8, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class BasicBlockGN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.n1 = _make_gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.n2 = _make_gn(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _make_gn(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.n1(self.conv1(x)))
        out = self.n2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class ResNet18GN(nn.Module):
    """Sample-independent GroupNorm ResNet-18 (strictly ReLU, exact identical_ctrl == 0.0)."""

    def __init__(self, num_classes: int = 100, base_width: int = 64):
        super().__init__()
        self.in_ch = base_width
        self.conv1 = nn.Conv2d(3, base_width, kernel_size=3, stride=1, padding=1, bias=False)
        self.n1 = _make_gn(base_width)
        self.layer1 = self._make_layer(base_width, 2, stride=1)
        self.layer2 = self._make_layer(base_width * 2, 2, stride=2)
        self.layer3 = self._make_layer(base_width * 4, 2, stride=2)
        self.layer4 = self._make_layer(base_width * 8, 2, stride=2)
        self.fc = nn.Linear(base_width * 8, num_classes)

    def _make_layer(self, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlockGN(self.in_ch, out_ch, stride=stride)]
        self.in_ch = out_ch
        for _ in range(1, blocks):
            layers.append(BasicBlockGN(self.in_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.n1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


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
    logits = model(xb)
    loss = F.cross_entropy(logits, yb)
    loss.backward()
    return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])


def sgd_step_vec(model: nn.Module, theta: torch.Tensor, xb: torch.Tensor, yb: torch.Tensor, lr: float, wd: float) -> torch.Tensor:
    g = compute_grad_vec(model, theta, xb, yb)
    return theta * (1.0 - lr * wd) - lr * g


def measure_holonomy(
    model: nn.Module,
    theta: torch.Tensor,
    b1: tuple,
    b2: tuple,
    x_probe: torch.Tensor,
    lr: float,
    wd: float,
) -> dict:
    x1, y1 = b1
    x2, y2 = b2
    model.eval()
    g1 = compute_grad_vec(model, theta, x1, y1)
    g2 = compute_grad_vec(model, theta, x2, y2)
    th1 = theta * (1.0 - lr * wd) - lr * g1
    th21 = sgd_step_vec(model, th1, x2, y2, lr, wd)
    th2 = theta * (1.0 - lr * wd) - lr * g2
    th12 = sgd_step_vec(model, th2, x1, y1, lr, wd)

    d1 = (th1 - theta).norm().item()
    d2 = (th2 - theta).norm().item()
    c_param_norm = (th21 - th12).norm().item() / (d1 + d2 + 1e-12)

    with torch.no_grad():
        vec_to_params(model, th21)
        f21 = model(x_probe)
        vec_to_params(model, th12)
        f12 = model(x_probe)
        c_func_raw = (f21 - f12).norm().item() / math.sqrt(float(x_probe.shape[0]))
        c_func_norm = c_func_raw / (
            (f21.norm().item() + f12.norm().item()) / (2.0 * math.sqrt(float(x_probe.shape[0]))) + 1e-12
        )

    th11_a = sgd_step_vec(model, th1, x1, y1, lr, wd)
    th11_b = sgd_step_vec(model, th1, x1, y1, lr, wd)
    identical_ctrl = (th11_a - th11_b).norm().item()

    vec_to_params(model, theta)
    model.train()
    return {
        "C_param_norm": float(c_param_norm),
        "C_func_norm": float(c_func_norm),
        "identical_ctrl": float(identical_ctrl),
    }


@torch.no_grad()
def evaluate_dataset(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 256):
    model.eval()
    n = x.shape[0]
    losses = []
    margins = []
    correct = 0
    for i in range(0, n, batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        logits = model(xb)
        per_loss = F.cross_entropy(logits, yb, reduction="none")
        losses.append(per_loss)
        preds = logits.argmax(dim=1)
        correct += int((preds == yb).sum().item())
        true_l = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb.unsqueeze(1), -1e9)
        max_other = masked.max(dim=1).values
        margins.append(true_l - max_other)
    all_loss = torch.cat(losses)
    all_margin = torch.cat(margins)
    model.train()
    return {
        "loss": float(all_loss.mean().item()),
        "acc": float(correct / max(1, n)),
        "margin_p10": float(torch.quantile(all_margin, 0.10).item()),
        "loss_f16": all_loss.detach().cpu().numpy().astype(np.float16),
    }


@torch.no_grad()
def evaluate_full(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    is_noisy: torch.Tensor = None,
) -> dict:
    tr = evaluate_dataset(model, x_tr, y_tr)
    te = evaluate_dataset(model, x_te, y_te)
    diverged = (not math.isfinite(tr["loss"])) or (not math.isfinite(te["loss"]))
    out = {
        "train_loss": tr["loss"],
        "train_acc": tr["acc"],
        "test_loss": te["loss"],
        "test_acc": te["acc"],
        "margin_p10": te["margin_p10"],
        "diverged": bool(diverged),
        "tr_loss_f16": tr["loss_f16"],
    }
    if is_noisy is not None and bool(is_noisy.any()):
        clean_mask = ~is_noisy
        out["clean_subset_acc"] = (
            evaluate_dataset(model, x_tr[clean_mask], y_tr[clean_mask])["acc"] if bool(clean_mask.any()) else 0.0
        )
        out["noisy_subset_acc"] = evaluate_dataset(model, x_tr[is_noisy], y_tr[is_noisy])["acc"]
        out["memorized_reached"] = bool(out["noisy_subset_acc"] >= 0.70 or out["train_acc"] >= 0.90)
    else:
        out["clean_subset_acc"] = tr["acc"]
        out["noisy_subset_acc"] = 0.0
        out["memorized_reached"] = bool(tr["acc"] >= 0.90)
    return out


def _solve_assignment(sim_matrix: np.ndarray) -> np.ndarray:
    """Maximize trace of similarity matrix; uses Hungarian if available else greedy."""
    if linear_sum_assignment is not None:
        _, col_ind = linear_sum_assignment(-sim_matrix)
        return col_ind
    n = sim_matrix.shape[0]
    used = set()
    perm = np.zeros(n, dtype=np.int64)
    for i in range(n):
        order = np.argsort(-sim_matrix[i])
        for j in order:
            if int(j) not in used:
                perm[i] = int(j)
                used.add(int(j))
                break
    return perm


def perm_align_resnet_gn(model_ref: nn.Module, theta_a: torch.Tensor, theta_b: torch.Tensor) -> torch.Tensor:
    """
    Exact function-preserving channel permutation alignment of theta_b to theta_a
    across all internal BasicBlock (conv1 -> n1 -> conv2) channels.
    For GroupNorm(G, C), permuting within each group preserves normalization identically;
    we align channels within each GroupNorm group to guarantee 0 function drift!
    """
    m_a = ResNet18GN(num_classes=model_ref.fc.out_features, base_width=RESNET_BASE).to(DEVICE, DTYPE)
    m_b = ResNet18GN(num_classes=model_ref.fc.out_features, base_width=RESNET_BASE).to(DEVICE, DTYPE)
    vec_to_params(m_a, theta_a)
    vec_to_params(m_b, theta_b)

    with torch.no_grad():
        for layer_name in ("layer1", "layer2", "layer3", "layer4"):
            la = getattr(m_a, layer_name)
            lb = getattr(m_b, layer_name)
            for ba, bb in zip(la, lb):
                c_out = ba.conv1.weight.shape[0]
                g = ba.n1.num_groups
                gs = c_out // g
                w1a = ba.conv1.weight.reshape(c_out, -1)
                w1b = bb.conv1.weight.reshape(c_out, -1)
                w2a = ba.conv2.weight.permute(1, 0, 2, 3).reshape(c_out, -1)
                w2b = bb.conv2.weight.permute(1, 0, 2, 3).reshape(c_out, -1)
                fa = torch.cat([w1a, w2a], dim=1)
                fb = torch.cat([w1b, w2b], dim=1)

                full_perm = torch.arange(c_out, device=DEVICE)
                # Permute groups first (exact symmetry of GroupNorm), then channels inside each group
                grp_a = fa.reshape(g, gs, -1).mean(dim=1)
                grp_b = fb.reshape(g, gs, -1).mean(dim=1)
                sim_g = (grp_a @ grp_b.T).detach().cpu().numpy()
                perm_g = _solve_assignment(sim_g)
                for gi_new, gi_old in enumerate(perm_g):
                    sa = fa[gi_new * gs : (gi_new + 1) * gs]
                    sb = fb[gi_old * gs : (gi_old + 1) * gs]
                    sim_c = (sa @ sb.T).detach().cpu().numpy()
                    perm_c = _solve_assignment(sim_c)
                    for ci_new, ci_old in enumerate(perm_c):
                        full_perm[gi_new * gs + ci_new] = int(gi_old * gs + ci_old)

                bb.conv1.weight.copy_(bb.conv1.weight[full_perm])
                if bb.n1.weight is not None:
                    bb.n1.weight.copy_(bb.n1.weight[full_perm])
                if bb.n1.bias is not None:
                    bb.n1.bias.copy_(bb.n1.bias[full_perm])
                bb.conv2.weight.copy_(bb.conv2.weight[:, full_perm, :, :])

    return params_to_vec(m_b)


def project_core_lowrank(model: nn.Module, theta: torch.Tensor, rank_frac: float = 0.25):
    """Low-rank / Kronecker-pruned core projection Pi_core(theta) per 2D+ weight tensor."""
    chunks = []
    meta = []
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            w = theta[offset : offset + n].view_as(p)
            offset += n
            if w.ndim >= 2:
                mat = w.reshape(w.shape[0], -1)
                m, k = mat.shape
                r = max(1, int(round(min(m, k) * rank_frac)))
                u, s, vh = torch.linalg.svd(mat, full_matrices=False)
                proj = (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]
                proj_norm = float(proj.norm().item())
                chunks.append(proj.reshape(-1))
                meta.append((m, k, r, proj_norm))
            else:
                chunks.append(w.reshape(-1))
                meta.append((n, 1, n, float(w.norm().item())))
    return torch.cat(chunks), meta


def project_random_subspace_isodof(
    model: nn.Module, theta_a: torch.Tensor, theta_b: torch.Tensor, meta_a: list, meta_b: list, seed: int
):
    """ISO-DOF Control #2: shared random orthonormal column subspace of identical rank & matched layer norm."""
    g = torch.Generator(device="cpu").manual_seed(55500 + seed)
    chunks_a, chunks_b = [], []
    offset = 0
    with torch.no_grad():
        for idx, p in enumerate(model.parameters()):
            n = p.numel()
            wa = theta_a[offset : offset + n].view_as(p)
            wb = theta_b[offset : offset + n].view_as(p)
            offset += n
            m, k, r, norm_a = meta_a[idx]
            _, _, _, norm_b = meta_b[idx]
            if wa.ndim >= 2:
                rand_mat = torch.randn(m, r, generator=g, dtype=DTYPE).to(DEVICE)
                q, _ = torch.linalg.qr(rand_mat, mode="reduced")
                ma = wa.reshape(m, k)
                mb = wb.reshape(m, k)
                pa = q @ (q.T @ ma)
                pb = q @ (q.T @ mb)
                pa = pa * (norm_a / (pa.norm().item() + 1e-12))
                pb = pb * (norm_b / (pb.norm().item() + 1e-12))
                chunks_a.append(pa.reshape(-1))
                chunks_b.append(pb.reshape(-1))
            else:
                chunks_a.append(wa.reshape(-1))
                chunks_b.append(wb.reshape(-1))
    return torch.cat(chunks_a), torch.cat(chunks_b)


def eval_path_barrier(
    model: nn.Module,
    waypoints: list,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    pts_per_seg: int,
) -> dict:
    """Evaluate max train/test loss barrier and acc barrier along a piecewise-linear path."""
    tr_losses, te_losses, te_accs = [], [], []
    n_segs = len(waypoints) - 1
    for seg_i in range(n_segs):
        w0, w1 = waypoints[seg_i], waypoints[seg_i + 1]
        ts = np.linspace(0.0, 1.0, pts_per_seg)
        for ti, t in enumerate(ts):
            if seg_i > 0 and ti == 0:
                continue
            vec = (1.0 - float(t)) * w0 + float(t) * w1
            vec_to_params(model, vec)
            tr_ev = evaluate_dataset(model, x_tr, y_tr)
            te_ev = evaluate_dataset(model, x_te, y_te)
            tr_losses.append(tr_ev["loss"])
            te_losses.append(te_ev["loss"])
            te_accs.append(te_ev["acc"])

    end_tr = 0.5 * (tr_losses[0] + tr_losses[-1])
    end_te = 0.5 * (te_losses[0] + te_losses[-1])
    end_acc = 0.5 * (te_accs[0] + te_accs[-1])
    return {
        "train_barrier": float(max(tr_losses) - end_tr),
        "test_barrier": float(max(te_losses) - end_te),
        "acc_drop_barrier": float(end_acc - min(te_accs)),
        "endpoint_test_acc": float(end_acc),
        "min_path_test_acc": float(min(te_accs)),
    }


def train_and_collect_snapshots(
    mode: str,
    seed: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    is_noisy: torch.Tensor,
    all_curves: list,
    traj_store: dict,
):
    set_seed(seed)
    model = ResNet18GN(num_classes=100, base_width=RESNET_BASE).to(DEVICE, DTYPE)
    theta = params_to_vec(model)
    n_tr = x_tr.shape[0]
    x_probe = x_te[: min(64, x_te.shape[0])]

    best_te = -1.0
    best_ep = 1
    snaps = {}
    ep_thetas = {}
    t1_history = []
    t2_history = []
    global_step = 0

    for ep in range(1, EPOCHS + 1):
        perm = torch.randperm(n_tr, device=DEVICE)
        for i in range(0, n_tr, BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            xb = augment_batch(x_tr[idx])
            yb = y_tr[idx]
            global_step += 1
            theta = sgd_step_vec(model, theta, xb, yb, LR, WD)

        vec_to_params(model, theta)
        ev = evaluate_full(model, x_tr, y_tr, x_te, y_te, is_noisy=is_noisy)
        ep_thetas[ep] = theta.detach().clone()

        if ep <= T1_WINDOW and ev["test_acc"] >= best_te:
            best_te = ev["test_acc"]
            best_ep = ep

        if ep in (1, max(1, T1_WINDOW // 2), T1_WINDOW, max(1, (T1_WINDOW + EPOCHS) // 2), EPOCHS):
            b1 = (x_tr[:BATCH_SIZE], y_tr[:BATCH_SIZE])
            b2 = (x_tr[BATCH_SIZE : 2 * BATCH_SIZE], y_tr[BATCH_SIZE : 2 * BATCH_SIZE])
            hol = measure_holonomy(model, theta, b1, b2, x_probe, LR, WD)
            all_curves.append(
                {
                    "exp_id": EXP_ID,
                    "part": "A_train_trajectory",
                    "regime": "adversarial",
                    "dataset": "CIFAR100",
                    "arch": "ResNet18_GN",
                    "mode": mode,
                    "arm": f"train_{mode}",
                    "seed": seed,
                    "epoch": ep,
                    "step": global_step,
                    **{k: v for k, v in ev.items() if k != "tr_loss_f16"},
                    **hol,
                }
            )
            if ep == EPOCHS:
                traj_store[f"train_{mode}_s{seed}"] = ev["tr_loss_f16"]

    mid_ep = max(best_ep, min(EPOCHS, (best_ep + EPOCHS) // 2))
    snaps["T1_peak"] = ep_thetas[best_ep]
    snaps["T1_to_T2_mid"] = ep_thetas[mid_ep]
    snaps["T2_final"] = ep_thetas[EPOCHS]

    # Collect K checkpoints around T1_peak and post-T2 for Part B (SWA)
    t1_eps = sorted(ep_thetas.keys(), key=lambda e: abs(e - best_ep))[:SWA_K]
    t2_eps = list(range(max(1, EPOCHS - SWA_K + 1), EPOCHS + 1))
    t1_history = [ep_thetas[e] for e in t1_eps]
    t2_history = [ep_thetas[e] for e in t2_eps]

    vec_to_params(model, snaps["T2_final"])
    final_ev = evaluate_full(model, x_tr, y_tr, x_te, y_te, is_noisy=is_noisy)
    return snaps, t1_history, t2_history, final_ev


def run_exp115() -> None:
    t0 = time.time()
    print(f"Starting {EXP_ID} (Stage3-Adversarial: Core-Retreat LMC vs Iso-DOF & SWA) | FAST_SMOKE={FAST_SMOKE} | DEVICE={DEVICE}")
    all_metrics, all_curves, completed_keys = load_resume_checkpoint()
    traj_store = {}

    x_tr_base, y_tr_base, x_te, y_te, num_classes = load_cifar100(seed=0)
    x_probe = x_te[: min(64, x_te.shape[0])]
    model = ResNet18GN(num_classes=num_classes, base_width=RESNET_BASE).to(DEVICE, DTYPE)

    for mode in MODES:
        frac = 0.0 if mode == "Clean" else (NOISE_FRAC if mode == "Noise20" else 1.0)
        y_tr, is_noisy = corrupt_labels(y_tr_base, num_classes, frac, seed=115)
        b1 = (x_tr_base[:BATCH_SIZE], y_tr[:BATCH_SIZE])
        b2 = (x_tr_base[BATCH_SIZE : 2 * BATCH_SIZE], y_tr[BATCH_SIZE : 2 * BATCH_SIZE])

        for pair_idx, (seed_a, seed_b) in enumerate(SEED_PAIRS):
            run_key = f"AB_lmc_and_swa|CIFAR100|ResNet18_GN|{mode}|pair_{seed_a}_{seed_b}"
            if run_key in completed_keys:
                continue
            print(f"\n[Mode={mode} | Pair=({seed_a},{seed_b})] Training models A & B...")
            pair_curves = []
            pair_metrics = []
            snaps_a, t1_hist_a, t2_hist_a, fin_a = train_and_collect_snapshots(
                mode, seed_a, x_tr_base, y_tr, x_te, y_te, is_noisy, pair_curves, traj_store
            )
            snaps_b, _, _, fin_b = train_and_collect_snapshots(
                mode, seed_b, x_tr_base, y_tr, x_te, y_te, is_noisy, pair_curves, traj_store
            )

            # Part A: Evaluate 6 LMC paths at T1_peak, T1_to_T2_mid, T2_final
            for stage in ("T1_peak", "T1_to_T2_mid", "T2_final"):
                th_a = snaps_a[stage]
                th_b = snaps_b[stage]
                vec_to_params(model, th_a)
                ev_a = evaluate_full(model, x_tr_base, y_tr, x_te, y_te, is_noisy=is_noisy)
                hol_a = measure_holonomy(model, th_a, b1, b2, x_probe, LR, WD)

                th_b_perm = perm_align_resnet_gn(model, th_a, th_b)
                core_a, meta_a = project_core_lowrank(model, th_a, rank_frac=CORE_RANK_FRAC)
                core_b, meta_b = project_core_lowrank(model, th_b, rank_frac=CORE_RANK_FRAC)

                # Iso-DOF Control #1: exact norm shrinkage toward origin
                alpha_a = float(core_a.norm().item() / (th_a.norm().item() + 1e-12))
                alpha_b = float(core_b.norm().item() / (th_b.norm().item() + 1e-12))
                shrink_a = alpha_a * th_a
                shrink_b = alpha_b * th_b

                # Iso-DOF Control #2: shared random orthonormal subspace of exact same rank & norm
                rsub_a, rsub_b = project_random_subspace_isodof(
                    model, th_a, th_b, meta_a, meta_b, seed=100 * pair_idx + len(stage)
                )

                # Iso-DOF Control #3: random isotropic waypoints matched to exact core norms
                g_wp = torch.Generator(device="cpu").manual_seed(77700 + pair_idx * 17 + len(stage))
                w_a = torch.randn(th_a.shape[0], generator=g_wp, dtype=DTYPE).to(DEVICE)
                w_b = torch.randn(th_b.shape[0], generator=g_wp, dtype=DTYPE).to(DEVICE)
                w_a = w_a * (core_a.norm().item() / (w_a.norm().item() + 1e-12))
                w_b = w_b * (core_b.norm().item() / (w_b.norm().item() + 1e-12))

                paths = {
                    "linear_1seg": ([th_a, th_b], EVAL_POINTS_1SEG),
                    "perm_aligned_1seg": ([th_a, th_b_perm], EVAL_POINTS_1SEG),
                    "core_retreat_3seg": ([th_a, core_a, core_b, th_b], EVAL_POINTS_PER_SEG),
                    "shrink_origin_3seg": ([th_a, shrink_a, shrink_b, th_b], EVAL_POINTS_PER_SEG),
                    "rand_subspace_3seg": ([th_a, rsub_a, rsub_b, th_b], EVAL_POINTS_PER_SEG),
                    "rand_waypoint_3seg": ([th_a, w_a, w_b, th_b], EVAL_POINTS_PER_SEG),
                }

                for path_name, (wps, n_pts) in paths.items():
                    bar = eval_path_barrier(model, wps, x_tr_base, y_tr, x_te, y_te, n_pts)
                    row = {
                        "exp_id": EXP_ID,
                        "part": "A_lmc_core_retreat_vs_isodof",
                        "regime": "adversarial",
                        "dataset": "CIFAR100",
                        "arch": "ResNet18_GN",
                        "mode": mode,
                        "stage": stage,
                        "arm": path_name,
                        "seed": seed_a,
                        "pair": f"{seed_a}-{seed_b}",
                        "run_key": run_key,
                        "train_acc": ev_a["train_acc"],
                        "test_acc": bar["endpoint_test_acc"],
                        "min_path_test_acc": bar["min_path_test_acc"],
                        "train_barrier": bar["train_barrier"],
                        "test_barrier": bar["test_barrier"],
                        "acc_drop_barrier": bar["acc_drop_barrier"],
                        "core_norm_ratio": alpha_a,
                        "memorized_reached": bool(fin_a["memorized_reached"] and fin_b["memorized_reached"]),
                        "diverged": ev_a["diverged"],
                        **hol_a,
                    }
                    pair_metrics.append(row)
                    print(
                        f"  [A] {mode:12s} {stage:13s} {path_name:19s}: "
                        f"te_bar={bar['test_barrier']:+.3f} tr_bar={bar['train_barrier']:+.3f} "
                        f"acc_drop={bar['acc_drop_barrier']:+.3f}"
                    )

            # Part B: SWA Asymmetric Valley (seed_a checkpoints)
            swa_t1 = torch.stack(t1_hist_a, dim=0).mean(dim=0)
            swa_t2 = torch.stack(t2_hist_a, dim=0).mean(dim=0)
            swa_arms = [
                ("Single_T1", snaps_a["T1_peak"]),
                ("SWA_T1", swa_t1),
                ("Single_T2", snaps_a["T2_final"]),
                ("SWA_T2", swa_t2),
            ]
            for arm_name, th_eval in swa_arms:
                vec_to_params(model, th_eval)
                ev = evaluate_full(model, x_tr_base, y_tr, x_te, y_te, is_noisy=is_noisy)
                hol = measure_holonomy(model, th_eval, b1, b2, x_probe, LR, WD)
                row = {
                    "exp_id": EXP_ID,
                    "part": "B_swa_asymmetric_valley",
                    "regime": "adversarial",
                    "dataset": "CIFAR100",
                    "arch": "ResNet18_GN",
                    "mode": mode,
                    "arm": arm_name,
                    "seed": seed_a,
                    "run_key": run_key,
                    **{k: v for k, v in ev.items() if k != "tr_loss_f16"},
                    **hol,
                }
                pair_metrics.append(row)
                print(
                    f"  [B] {mode:12s} {arm_name:10s} s{seed_a}: "
                    f"te_acc={ev['test_acc']:.3f} margin_p10={ev['margin_p10']:.3f} C_param={hol['C_param_norm']:.4f}"
                )

            all_curves.extend(pair_curves)
            all_metrics.extend(pair_metrics)
            completed_keys.add(run_key)
            append_checkpoint_records(pair_metrics, pair_curves)

    metrics_path = os.path.join(RESULTS_DIR, f"metrics_{EXP_ID}.jsonl")
    curves_path = os.path.join(RESULTS_DIR, f"learning_curves_{EXP_ID}.jsonl")
    traj_path = os.path.join(RESULTS_DIR, f"example_trajectories_{EXP_ID}.npz")
    plot_path = os.path.join(RESULTS_DIR, f"{EXP_ID}_summary.png")

    with open(metrics_path, "w") as f:
        for r in all_metrics:
            f.write(json.dumps(r) + "\n")
    with open(curves_path, "w") as f:
        for r in all_curves:
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(traj_path, **traj_store)
    plot_summary(all_metrics, plot_path)
    print_kill_criteria(all_metrics)
    print(f"\nCompleted {EXP_ID} in {time.time() - t0:.1f}s. Saved {len(all_metrics)} metric rows, {len(all_curves)} curve rows.")


def print_kill_criteria(all_metrics: list) -> None:
    print("\n=== PRE-REGISTERED ADVERSARIAL KILL CRITERIA (exp115: K1-K4) ===")
    max_ctrl = max(m["identical_ctrl"] for m in all_metrics)
    k1 = "PASS" if max_ctrl < 1e-12 else "FALSIFIED"
    print(f"[K1 Exact Negative Control] max identical_ctrl = {max_ctrl:.2e} -> {k1}")

    sub_a = [m for m in all_metrics if m["part"] == "A_lmc_core_retreat_vs_isodof"]
    def _bar(mode, stage, arm):
        vals = [m["test_barrier"] for m in sub_a if m["mode"] == mode and m["stage"] == stage and m["arm"] == arm]
        return float(np.mean(vals)) if vals else float("nan")

    k2_ok = True
    for mode in ("Clean", "Noise20"):
        b_core = _bar(mode, "T1_peak", "core_retreat_3seg")
        b_lin = _bar(mode, "T1_peak", "linear_1seg")
        b_shr = _bar(mode, "T1_peak", "shrink_origin_3seg")
        b_rsub = _bar(mode, "T1_peak", "rand_subspace_3seg")
        b_rwp = _bar(mode, "T1_peak", "rand_waypoint_3seg")
        beats_all = (b_core < b_shr) and (b_core < b_rsub) and (b_core < b_rwp) and (b_core < b_lin)
        k2_ok = k2_ok and beats_all
        print(
            f"[K2 Iso-DOF {mode:7s} T1] core={b_core:.3f} vs lin={b_lin:.3f} | "
            f"shrink={b_shr:.3f} | rand_sub={b_rsub:.3f} | rand_wp={b_rwp:.3f} -> {'PASS' if beats_all else 'FALSIFIED'}"
        )
    print(f"[K2 Overall Iso-DOF Verdict] -> {'PASS' if k2_ok else 'FALSIFIED'}")

    b_n20_t1 = _bar("Noise20", "T1_peak", "core_retreat_3seg")
    b_n20_t2 = _bar("Noise20", "T2_final", "core_retreat_3seg")
    shuf_acc = float(np.mean([m["test_acc"] for m in sub_a if m["mode"] == "Shuffled_100" and m["arm"] == "core_retreat_3seg"]))
    k3 = "PASS" if (b_n20_t2 > b_n20_t1 and shuf_acc < 0.05) else "FALSIFIED"
    print(f"[K3 T1->T2 & Shuffled] Noise20 core_bar T1={b_n20_t1:.3f} -> T2={b_n20_t2:.3f} | Shuffled te_acc={shuf_acc:.3f} -> {k3}")

    sub_b = [m for m in all_metrics if m["part"] == "B_swa_asymmetric_valley"]
    def _swa(mode, arm, key):
        vals = [m[key] for m in sub_b if m["mode"] == mode and m["arm"] == arm]
        return float(np.mean(vals)) if vals else float("nan")
    gain_t1 = _swa("Noise20", "SWA_T1", "test_acc") - _swa("Noise20", "Single_T1", "test_acc")
    gain_t2 = _swa("Noise20", "SWA_T2", "test_acc") - _swa("Noise20", "Single_T2", "test_acc")
    hol_drop = _swa("Noise20", "Single_T1", "C_param_norm") - _swa("Noise20", "SWA_T1", "C_param_norm")
    k4 = "PASS" if (gain_t1 > 0.0 and gain_t1 >= gain_t2 and hol_drop > 0.0) else "FALSIFIED"
    print(f"[K4 SWA Asymmetric Valley] Noise20 gain_T1={gain_t1:+.3f} vs gain_T2={gain_t2:+.3f} | hol_drop={hol_drop:+.4f} -> {k4}")


def plot_summary(all_metrics: list, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sub_a = [m for m in all_metrics if m["part"] == "A_lmc_core_retreat_vs_isodof"]
    arms = [
        "linear_1seg",
        "perm_aligned_1seg",
        "core_retreat_3seg",
        "shrink_origin_3seg",
        "rand_subspace_3seg",
        "rand_waypoint_3seg",
    ]
    for ax_i, mode in enumerate(("Clean", "Noise20")):
        ax = axes[ax_i]
        vals = [
            float(np.mean([m["test_barrier"] for m in sub_a if m["mode"] == mode and m["stage"] == "T1_peak" and m["arm"] == a]))
            for a in arms
        ]
        ax.bar(range(len(arms)), vals)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, rotation=28, ha="right", fontsize=8)
        ax.set_ylabel("Test Loss Barrier (T1_peak)")
        ax.set_title(f"Part A: Iso-DOF LMC Kill-Test ({mode})")
        ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    sub_b = [m for m in all_metrics if m["part"] == "B_swa_asymmetric_valley" and m["mode"] == "Noise20"]
    swa_arms = ["Single_T1", "SWA_T1", "Single_T2", "SWA_T2"]
    vals_b = [float(np.mean([m["test_acc"] for m in sub_b if m["arm"] == a])) for a in swa_arms]
    ax.bar(range(len(swa_arms)), vals_b)
    ax.set_xticks(range(len(swa_arms)))
    ax.set_xticklabels(swa_arms, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Test Accuracy (Noise20)")
    ax.set_title("Part B: SWA Asymmetric Valley")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_exp115()
