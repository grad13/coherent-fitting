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

# ==============================================================================
# exp125 (Stage 3 Pillar 2 — P2-5):
#   Edible Staleness Critical Step-Size Phase Boundary eta_crit(tau)
#   - 2D sweep: staleness tau x learning rate eta on FashionMNIST & CIFAR10
#   - Architectures: CompleteP_tanh & CompleteP_ReLU_RMSNorm (3 seeds full / 1 smoke)
#   - Exact ring-buffer delayed CE-SGD:
#       theta_{t+1} = (1 - eta * wd) * theta_t - eta * g_{B_t}(theta_{t - tau})
#   - Initialized near an ofCopy twin stratum F_pi = Fix(S_pi) (delta_perp = 0.05)
#   - Tracks dist_Fpi_ratio, eta_crit_est(tau), test_acc, train_acc, C_param_norm,
#     diverged, and exact identical_ctrl == 0.0 at tau = 0.
#   - Pre-registered Kill Criteria K1-K4 | Resume-safe | T4 target
# ==============================================================================

FAST_SMOKE = False  # Top-level toggle (<10s zero-download synthetic smoke check)

EXP_ID = "exp125"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
CKPT_PATH = os.path.join(RESULTS_DIR, f"checkpoints_{EXP_ID}.jsonl")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

DATASETS = ["FashionMNIST", "CIFAR10"]
ARCHS = ["CompleteP_tanh", "CompleteP_ReLU_RMSNorm"]
DELTA_PERP = 0.05
WD = 0.10

if FAST_SMOKE:
    SEEDS = [0]
    TAUS = [0, 2, 4]
    ETAS = [0.02, 0.16, 0.64]
    N_TRAIN, N_TEST, BATCH_SIZE = 128, 32, 16
    MLP_WIDTH, MLP_DEPTH = 32, 2
    WARMUP_STEPS, N_STEPS, LOG_EVERY = 4, 12, 6
    PROBE_PAIRS = 2
else:
    SEEDS = [0, 1, 2]
    TAUS = [0, 1, 2, 4, 8]
    ETAS = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28]
    N_TRAIN, N_TEST, BATCH_SIZE = 4096, 1024, 128
    MLP_WIDTH, MLP_DEPTH = 128, 3
    WARMUP_STEPS, N_STEPS, LOG_EVERY = 40, 120, 30
    PROBE_PAIRS = 4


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
    print(f"[Resume] Loaded {len(all_metrics)} metrics, {len(all_curves)} curves ({len(completed_keys)} keys)")
    return all_metrics, all_curves, completed_keys


def append_checkpoint_records(metric_rows: list, curve_rows: list) -> None:
    if FAST_SMOKE:
        return
    with open(CKPT_PATH, "a") as f:
        for r in curve_rows:
            f.write(json.dumps({**r, "record_type": "curve"}) + "\n")
        for r in metric_rows:
            f.write(json.dumps({**r, "record_type": "metric"}) + "\n")
        f.flush()


def load_vision_dataset(name: str, seed: int = 0):
    """Fixed 2*x - 1 scaling; zero global dataset statistics."""
    num_classes = 10
    shape = (3, 32, 32) if name == "CIFAR10" else (1, 28, 28)
    if FAST_SMOKE:
        g = torch.Generator().manual_seed(1250 + seed + (0 if name == "FashionMNIST" else 77))
        proto = torch.randn(num_classes, *shape, generator=g) * 0.5
        y_tr = torch.randint(0, num_classes, (N_TRAIN,), generator=g)
        y_te = torch.randint(0, num_classes, (N_TEST,), generator=g)
        x_tr = torch.clamp(proto[y_tr] + torch.randn(N_TRAIN, *shape, generator=g) * 0.25, -1.0, 1.0)
        x_te = torch.clamp(proto[y_te] + torch.randn(N_TEST, *shape, generator=g) * 0.25, -1.0, 1.0)
        return x_tr.to(DEVICE, DTYPE), y_tr.to(DEVICE), x_te.to(DEVICE, DTYPE), y_te.to(DEVICE), num_classes

    import torchvision
    os.makedirs("./data", exist_ok=True)
    ds_cls = {"CIFAR10": torchvision.datasets.CIFAR10, "FashionMNIST": torchvision.datasets.FashionMNIST}.get(name)
    if ds_cls is None:
        raise ValueError(f"Unknown dataset: {name}")
    splits = []
    for train_flag, lim in ((True, N_TRAIN), (False, N_TEST)):
        ds = ds_cls("./data", train=train_flag, download=True)
        x = torch.as_tensor(ds.data[:lim], dtype=torch.float32) / 255.0
        x = (x.permute(0, 3, 1, 2) if name == "CIFAR10" else x.unsqueeze(1)) * 2.0 - 1.0
        y = torch.as_tensor(ds.targets[:lim], dtype=torch.long)
        splits.append((x.to(DEVICE, DTYPE), y.to(DEVICE)))
    return splits[0][0], splits[0][1], splits[1][0], splits[1][1], num_classes


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)) * self.weight


class CompletePResidualMLP(nn.Module):
    """CompleteP residual MLP supporting CompleteP_tanh and CompleteP_ReLU_RMSNorm with twin pairing."""

    def __init__(self, arch: str, in_dim: int, num_classes: int = 10, width: int = 128, depth: int = 3):
        super().__init__()
        assert width % 2 == 0, "width must be even for ofCopy twin pairing"
        if arch not in ("CompleteP_tanh", "CompleteP_ReLU_RMSNorm"):
            raise ValueError(f"Unsupported arch (ReLU or tanh only): {arch}")
        self.arch = arch
        self.width = width
        self.m_pairs = width // 2
        self.depth = depth
        self.res_scale = 1.0 / math.sqrt(float(depth))
        self.in_proj = nn.Linear(in_dim, width, bias=False)
        self.blocks = nn.ModuleList([nn.Linear(width, width, bias=False) for _ in range(depth)])
        self.norms = nn.ModuleList([RMSNorm(width) for _ in range(depth)])
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x.reshape(x.shape[0], -1))
        for blk, norm in zip(self.blocks, self.norms):
            if self.arch == "CompleteP_tanh":
                h = h + self.res_scale * torch.tanh(blk(norm(h)))
            else:
                h = h + self.res_scale * norm(F.relu(blk(h)))
        return self.head(h)

    def swap_index_vec(self) -> torch.Tensor:
        """Exact involution index permutation S_pi swapping twin channels (2j, 2j+1)."""
        parts, offset, m = [], 0, self.m_pairs
        for name, p in self.named_parameters():
            dev = p.device
            if name == "in_proj.weight":
                idx = torch.arange(p.numel(), device=dev).view(m, 2, p.shape[1])
                sw = idx[:, [1, 0], :].reshape(-1)
            elif name.startswith("blocks."):
                idx = torch.arange(p.numel(), device=dev).view(m, 2, m, 2)
                sw = idx[:, [1, 0], :, :][:, :, :, [1, 0]].reshape(-1)
            elif name.startswith("norms."):
                idx = torch.arange(p.numel(), device=dev).view(m, 2)
                sw = idx[:, [1, 0]].reshape(-1)
            elif name == "head.weight":
                idx = torch.arange(p.numel(), device=dev).view(p.shape[0], m, 2)
                sw = idx[:, :, [1, 0]].reshape(-1)
            elif name == "head.bias":
                sw = torch.arange(p.numel(), device=dev)
            else:
                raise ValueError(f"Unexpected parameter {name}")
            parts.append(sw + offset)
            offset += p.numel()
        swap_idx = torch.cat(parts)
        assert (swap_idx[swap_idx] == torch.arange(offset, device=swap_idx.device)).all()
        return swap_idx

    @torch.no_grad()
    def init_ofcopy_on_fpi(self, seed: int) -> None:
        """Initialize exact ofCopy twin-paired parameters lying strictly on F_pi = Fix(S_pi)."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        m = self.m_pairs
        w_in = torch.randn(m, self.in_proj.in_features, generator=g) / math.sqrt(self.in_proj.in_features)
        self.in_proj.weight.copy_(w_in.unsqueeze(1).expand(m, 2, -1).reshape(self.width, -1).to(DEVICE, DTYPE))
        for blk, norm in zip(self.blocks, self.norms):
            wb = torch.randn(m, m, generator=g) / math.sqrt(float(m))
            w_twin = (0.5 * wb).unsqueeze(1).unsqueeze(3).expand(m, 2, m, 2).reshape(self.width, self.width)
            blk.weight.copy_(w_twin.to(DEVICE, DTYPE))
            norm.weight.fill_(1.0)
        wh = torch.randn(self.head.out_features, m, generator=g) / math.sqrt(float(m))
        self.head.weight.copy_((0.5 * wh).unsqueeze(2).expand(self.head.out_features, m, 2).reshape(self.head.out_features, self.width).to(DEVICE, DTYPE))
        self.head.bias.zero_()


def params_to_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def vec_to_params(model: nn.Module, vec: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[offset : offset + n].view_as(p))
            offset += n


def project_fpi(v: torch.Tensor, swap_idx: torch.Tensor) -> tuple:
    """Orthogonal decomposition v = Pi_par(v) + Pi_perp(v) wrt F_pi = Fix(S_pi)."""
    v_sw = v[swap_idx]
    return 0.5 * (v + v_sw), 0.5 * (v - v_sw)


def dist_to_fpi(theta: torch.Tensor, swap_idx: torch.Tensor) -> float:
    _, v_perp = project_fpi(theta, swap_idx)
    return float(v_perp.norm().item())


def compute_grad_vec(model: nn.Module, theta: torch.Tensor, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
    vec_to_params(model, theta)
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(xb), yb)
    loss.backward()
    return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])


def decoupled_sgd_step(model: nn.Module, theta: torch.Tensor, xb: torch.Tensor, yb: torch.Tensor, lr: float, wd: float) -> tuple:
    g = compute_grad_vec(model, theta, xb, yb)
    return theta * (1.0 - lr * wd) - lr * g, g


@torch.no_grad()
def _eval_split(model: nn.Module, x: torch.Tensor, y: torch.Tensor, with_margins: bool = False):
    losses, margins, correct = [], [], 0
    for i in range(0, x.shape[0], 256):
        xb, yb = x[i : i + 256], y[i : i + 256]
        logits = model(xb)
        losses.append(F.cross_entropy(logits, yb, reduction="none"))
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
        if with_margins:
            true_l = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
            masked = logits.clone().scatter_(1, yb.unsqueeze(1), -1e9)
            margins.append(true_l - masked.max(dim=1).values)
    loss_all = torch.cat(losses)
    margin_all = torch.cat(margins) if with_margins else None
    return loss_all, margin_all, correct / float(x.shape[0])


@torch.no_grad()
def eval_model_snapshot(model: nn.Module, x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor):
    model.eval()
    tr_loss_all, tr_margin_all, tr_acc = _eval_split(model, x_tr, y_tr, with_margins=True)
    te_loss_all, _, te_acc = _eval_split(model, x_te, y_te, with_margins=False)
    tr_ce, te_ce = float(tr_loss_all.mean().item()), float(te_loss_all.mean().item())
    diverged = bool((not math.isfinite(tr_ce)) or (not math.isfinite(te_ce)) or tr_ce > 1e3)
    return {
        "train_ce": tr_ce if math.isfinite(tr_ce) else 1e4,
        "train_acc": tr_acc,
        "test_ce": te_ce if math.isfinite(te_ce) else 1e4,
        "test_acc": te_acc,
        "gen_gap_acc": tr_acc - te_acc,
        "margin_p10": float(torch.quantile(tr_margin_all, 0.10).item()) if math.isfinite(tr_ce) else -1e3,
        "diverged": diverged,
        "tr_loss_f16": tr_loss_all.clamp(max=1e4).to(torch.float16).cpu().numpy(),
        "tr_margin_f16": tr_margin_all.clamp(-1e4, 1e4).to(torch.float16).cpu().numpy(),
    }


def probe_commutator(model: nn.Module, theta: torch.Tensor, x_tr: torch.Tensor, y_tr: torch.Tensor, lr: float, wd: float, seed: int) -> tuple:
    """Measure mean C_param_norm and exact identical_ctrl (B1 == B1 -> 0.0)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = x_tr.shape[0]
    c_norms, ctrls = [], []
    lr_p = min(lr, 0.05)
    for _ in range(PROBE_PAIRS):
        perm = torch.randperm(n, generator=g)[: 2 * BATCH_SIZE].to(DEVICE)
        i1, i2 = perm[:BATCH_SIZE], perm[BATCH_SIZE : 2 * BATCH_SIZE]
        x1, y1, x2, y2 = x_tr[i1], y_tr[i1], x_tr[i2], y_tr[i2]
        t1, _ = decoupled_sgd_step(model, theta, x1, y1, lr_p, wd)
        t2, _ = decoupled_sgd_step(model, theta, x2, y2, lr_p, wd)
        t21, _ = decoupled_sgd_step(model, t1, x2, y2, lr_p, wd)
        t12, _ = decoupled_sgd_step(model, t2, x1, y1, lr_p, wd)
        d1 = float((t1 - theta).norm().item())
        d2 = float((t2 - theta).norm().item())
        c_norms.append(float((t21 - t12).norm().item()) / (d1 + d2 + 1e-12))
        t11_a, _ = decoupled_sgd_step(model, t1, x1, y1, lr_p, wd)
        t11_b, _ = decoupled_sgd_step(model, t1, x1, y1, lr_p, wd)
        ctrls.append(float((t11_a - t11_b).norm().item()))
    vec_to_params(model, theta)
    return float(np.mean(c_norms)), float(np.max(ctrls))


def prepare_fpi_init(model: CompletePResidualMLP, x_tr: torch.Tensor, y_tr: torch.Tensor, swap_idx: torch.Tensor, seed: int):
    """Initialize ofCopy model on F_pi, warm up symmetrically on F_pi, then perturb by DELTA_PERP."""
    model.init_ofcopy_on_fpi(seed=12500 + seed)
    theta_par, _ = project_fpi(params_to_vec(model), swap_idx)
    vec_to_params(model, theta_par)

    g_wu = torch.Generator(device="cpu").manual_seed(12600 + seed)
    for _ in range(WARMUP_STEPS):
        idx = torch.randperm(x_tr.shape[0], generator=g_wu)[:BATCH_SIZE].to(DEVICE)
        theta_nxt, _ = decoupled_sgd_step(model, theta_par, x_tr[idx], y_tr[idx], lr=0.05, wd=WD)
        theta_par, _ = project_fpi(theta_nxt, swap_idx)

    g_p = torch.Generator(device="cpu").manual_seed(12700 + seed)
    u_rand = torch.randn(theta_par.shape, generator=g_p, dtype=DTYPE).to(DEVICE)
    _, u_perp = project_fpi(u_rand, swap_idx)
    u_perp = u_perp / (u_perp.norm() + 1e-12)
    theta_0 = theta_par + DELTA_PERP * u_perp
    return theta_0, dist_to_fpi(theta_0, swap_idx)


def _make_curve_row(meta: dict, step: int, ev: dict, d_cur: float, d_ratio: float, w_norm: float, rel_step: float, diverged: bool) -> dict:
    return {
        **meta, "step": step, "train_ce": ev["train_ce"], "train_acc": ev["train_acc"],
        "test_ce": ev["test_ce"], "test_acc": ev["test_acc"], "gen_gap_acc": ev["gen_gap_acc"],
        "margin_p10": ev["margin_p10"], "dist_Fpi": d_cur, "dist_Fpi_ratio": d_ratio,
        "weight_norm": w_norm, "rel_step_norm": rel_step, "diverged": diverged,
    }


def run_delayed_sgd(
    model: CompletePResidualMLP,
    theta_0: torch.Tensor,
    dist_0: float,
    swap_idx: torch.Tensor,
    batches: list,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    ev0: dict,
    tau: int,
    eta: float,
    meta: dict,
):
    """Execute exact ring-buffer delayed CE-SGD: theta_{t+1} = (1 - eta*wd)*theta_t - eta*g(theta_{t-tau})."""
    ring = [theta_0.clone() for _ in range(tau + 1)]
    theta_cur = theta_0.clone()
    diverged = False
    curves = [_make_curve_row(meta, 0, ev0, dist_0, 1.0, float(theta_0.norm().item()), 0.0, False)]
    loss_traj, margin_traj, last_ev = [ev0["tr_loss_f16"]], [ev0["tr_margin_f16"]], ev0

    for t, (xb, yb) in enumerate(batches):
        slot = t % (tau + 1)
        g = compute_grad_vec(model, ring[slot], xb, yb)
        theta_nxt = theta_cur * (1.0 - eta * WD) - eta * g
        step_norm = float((theta_nxt - theta_cur).norm().item())
        w_norm = float(theta_cur.norm().item())
        ring[slot] = theta_nxt
        theta_cur = theta_nxt

        if (not torch.isfinite(theta_cur).all()) or theta_cur.norm().item() > 1e4:
            diverged = True
            curves.append(_make_curve_row(meta, t + 1, last_ev, 1e6, 1e6, w_norm, 1e6, True))
            break

        step = t + 1
        if step % LOG_EVERY == 0 or step == N_STEPS:
            vec_to_params(model, theta_cur)
            ev = eval_model_snapshot(model, x_tr, y_tr, x_te, y_te)
            d_cur = dist_to_fpi(theta_cur, swap_idx)
            d_ratio = d_cur / (dist_0 + 1e-12)
            curves.append(_make_curve_row(meta, step, ev, d_cur, d_ratio, w_norm, step_norm / (w_norm + 1e-12), ev["diverged"]))
            loss_traj.append(ev["tr_loss_f16"])
            margin_traj.append(ev["tr_margin_f16"])
            last_ev = ev
            if ev["diverged"] or d_cur > 1e4:
                diverged = True
                break

    if diverged:
        dist_T, dist_ratio, c_norm, ident_ctrl = 1e6, 1e6, 0.0, 0.0
    else:
        dist_T = dist_to_fpi(theta_cur, swap_idx)
        dist_ratio = dist_T / (dist_0 + 1e-12)
        c_norm, ident_ctrl = probe_commutator(model, theta_cur, x_tr, y_tr, eta, WD, seed=12800 + meta["seed"])

    return {
        "final_ev": last_ev, "dist_T": dist_T, "dist_Fpi_ratio": dist_ratio,
        "C_param_norm": c_norm, "identical_ctrl": ident_ctrl, "diverged": diverged,
        "curves": curves, "loss_traj": np.stack(loss_traj), "margin_traj": np.stack(margin_traj),
    }


def print_kill_criteria(all_metrics: list) -> None:
    print("\n=== PRE-REGISTERED PILLAR-2 KILL CRITERIA (exp125: K1-K4) ===")
    max_ctrl = max(m["identical_ctrl"] for m in all_metrics)
    k1 = "PASS" if max_ctrl < 1e-12 else "FALSIFIED"
    print(f"[K1 Exact Negative Control] max identical_ctrl = {max_ctrl:.2e} -> {k1}")

    eta_means = [
        float(np.mean([m["eta_crit_est"] for m in all_metrics if m["tau"] == tau and m["eta"] == ETAS[0]]))
        for tau in TAUS
    ]
    non_inc = all(eta_means[i] >= eta_means[i + 1] - 1e-12 for i in range(len(TAUS) - 1))
    strict_drop = eta_means[0] > eta_means[-1]
    k2 = "PASS" if (non_inc and strict_drop) else "FALSIFIED"
    curve_str = ", ".join(f"tau={t}:{e:.3f}" for t, e in zip(TAUS, eta_means))
    print(f"[K2 Monotonic eta_crit(tau) Decrease] {curve_str} -> {k2}")

    # K3: Edible staleness regime at moderate tau > 0 (subcritical eta <= eta_crit_est)
    by_key = {(m["dataset"], m["arch"], m["seed"], m["tau"], m["eta"]): m for m in all_metrics}
    edible_pairs = []
    for m in all_metrics:
        if 0 < m["tau"] <= 4 and (not m["diverged"]) and m["eta"] <= m["eta_crit_est"] and m["dist_Fpi_ratio"] < 1.0:
            sync = by_key.get((m["dataset"], m["arch"], m["seed"], 0, m["eta"]))
            if sync and not sync["diverged"]:
                edible_pairs.append((m["test_acc"] - sync["test_acc"], m["dist_Fpi_ratio"] - sync["dist_Fpi_ratio"]))
    if edible_pairs:
        match_frac = float(np.mean([1.0 if (da >= -0.01 or dr <= 1e-4) else 0.0 for da, dr in edible_pairs]))
        mean_da = float(np.mean([da for da, _ in edible_pairs]))
        mean_dr = float(np.mean([dr for _, dr in edible_pairs]))
        k3 = "PASS" if match_frac >= 0.5 else "FALSIFIED"
    else:
        match_frac, mean_da, mean_dr, k3 = 0.0, 0.0, 0.0, "FALSIFIED"
    print(
        f"[K3 Edible Staleness Regime (subcritical moderate tau)] n={len(edible_pairs)}, "
        f"match/improve_frac={match_frac:.2f}, d_acc={mean_da:+.4f}, d_ratio={mean_dr:+.4f} -> {k3}"
    )

    # K4: Supercritical blowup for eta > eta_crit(tau)
    sub_vals = [m["dist_Fpi_ratio"] for m in all_metrics if m["eta_crit_est"] > 0 and m["eta"] <= m["eta_crit_est"] and not m["diverged"]]
    sup_rows = [m for m in all_metrics if m["eta_crit_est"] > 0 and m["eta"] > m["eta_crit_est"]]
    sup_viol = sum(1 for m in sup_rows if (not m["diverged"]) and m["dist_Fpi_ratio"] < 1.0)
    mean_sub = float(np.mean(sub_vals)) if sub_vals else 1.0
    mean_sup = float(np.mean([min(m["dist_Fpi_ratio"], 100.0) for m in sup_rows])) if sup_rows else 0.0
    k4 = "PASS" if (len(sup_rows) > 0 and sup_viol == 0 and mean_sup > 1.0 > mean_sub) else "FALSIFIED"
    print(
        f"[K4 Supercritical Blowup (eta > eta_crit)] n_sup={len(sup_rows)}, viol={sup_viol}, "
        f"mean_sub={mean_sub:.3f} vs mean_sup={mean_sup:.2f} -> {k4}"
    )


def plot_summary(all_metrics: list, out_path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    tau_labels = [str(t) for t in TAUS]
    eta_labels = [f"{e:g}" for e in ETAS]

    # Top row: 2D phase-diagram heatmaps (tau vs eta) per architecture
    for col, arch in enumerate(ARCHS):
        ax = axes[0, col]
        grid = np.zeros((len(TAUS), len(ETAS)), dtype=np.float64)
        div_mask = np.zeros((len(TAUS), len(ETAS)), dtype=bool)
        eta_crit_y = []
        for i, tau in enumerate(TAUS):
            crits = [m["eta_crit_est"] for m in all_metrics if m["arch"] == arch and m["tau"] == tau and m["eta"] == ETAS[0]]
            eta_crit_mean = float(np.mean(crits)) if crits else 0.0
            # Map eta_crit_mean to fractional y-coordinate for clean overlay
            if eta_crit_mean <= 0:
                eta_crit_y.append(-0.4)
            else:
                eta_crit_y.append(float(np.interp(math.log2(eta_crit_mean), [math.log2(e) for e in ETAS], range(len(ETAS)))))
            for j, eta in enumerate(ETAS):
                pts = [m for m in all_metrics if m["arch"] == arch and m["tau"] == tau and m["eta"] == eta]
                vals = [math.log10(min(max(m["dist_Fpi_ratio"], 1e-3), 100.0)) for m in pts]
                grid[i, j] = float(np.mean(vals)) if vals else 0.0
                div_mask[i, j] = any(m["diverged"] for m in pts)

        im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-0.8, vmax=0.8)
        for i in range(len(TAUS)):
            for j in range(len(ETAS)):
                if div_mask[i, j]:
                    ax.text(i, j, "X", ha="center", va="center", color="black", fontsize=9, fontweight="bold")
        ax.plot(range(len(TAUS)), eta_crit_y, "o-", color="lime", linewidth=2.2, markersize=6, label=r"$\eta_{\mathrm{crit}}(\tau)$")
        ax.set_xticks(range(len(TAUS)))
        ax.set_xticklabels(tau_labels)
        ax.set_yticks(range(len(ETAS)))
        ax.set_yticklabels(eta_labels)
        ax.set_xlabel("Gradient Staleness tau")
        ax.set_ylabel("Learning Rate eta")
        ax.set_title(f"Phase Boundary: {arch}\n(blue: contract <1, red: escape >=1, X: diverged)")
        ax.legend(loc="upper right", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="log10(dist_Fpi_ratio)")

    # Bottom-left: eta_crit(tau) curves by dataset & arch
    ax = axes[1, 0]
    for ds in DATASETS:
        for arch in ARCHS:
            means, stds = [], []
            for tau in TAUS:
                vals = [m["eta_crit_est"] for m in all_metrics if m["dataset"] == ds and m["arch"] == arch and m["tau"] == tau and m["eta"] == ETAS[0]]
                means.append(float(np.mean(vals)) if vals else 0.0)
                stds.append(float(np.std(vals)) if vals else 0.0)
            ax.errorbar(TAUS, means, yerr=stds, marker="o", capsize=3, label=f"{ds} | {arch}")
    ax.set_xlabel("Gradient Staleness tau")
    ax.set_ylabel(r"Empirical $\eta_{\mathrm{crit}}(\tau)$")
    ax.set_title(r"Critical Step-Size Curve $\eta_{\mathrm{crit}}(\tau)$")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # Bottom-right: Edible staleness test_acc & dist_Fpi_ratio vs tau at subcritical vs larger eta
    ax = axes[1, 1]
    probe_etas = [ETAS[0], ETAS[min(2, len(ETAS) - 1)], ETAS[min(4, len(ETAS) - 1)]]
    for eta in probe_etas:
        accs = []
        for tau in TAUS:
            pts = [m for m in all_metrics if m["tau"] == tau and m["eta"] == eta and not m["diverged"]]
            accs.append(float(np.mean([m["test_acc"] for m in pts])) if pts else float("nan"))
        ax.plot(TAUS, accs, "o-", label=f"eta={eta:g} test_acc")
    ax.set_xlabel("Gradient Staleness tau")
    ax.set_ylabel("Mean Non-Diverged Test Accuracy")
    ax.set_title("Edible Staleness Regime: Accuracy Retention vs tau")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_exp125() -> None:
    t0 = time.time()
    print(f"Starting {EXP_ID} (Stage3-Pillar2: Edible Staleness eta_crit Phase Boundary) | FAST_SMOKE={FAST_SMOKE} | DEVICE={DEVICE}")
    all_metrics, all_curves, completed_keys = load_resume_checkpoint()
    traj_path = os.path.join(RESULTS_DIR, f"example_trajectories_{EXP_ID}.npz")
    traj_store = dict(np.load(traj_path)) if (not FAST_SMOKE and os.path.exists(traj_path)) else {}

    for ds_name in DATASETS:
        x_tr, y_tr, x_te, y_te, num_classes = load_vision_dataset(ds_name, seed=0)
        in_dim = int(x_tr[0].numel())
        if f"{ds_name}_y_true" not in traj_store:
            traj_store[f"{ds_name}_y_true"] = y_tr.cpu().numpy().astype(np.int16)

        for arch in ARCHS:
            act = "tanh" if "tanh" in arch else "relu"
            for seed in SEEDS:
                set_seed(12500 + seed)
                model = CompletePResidualMLP(arch, in_dim, num_classes, MLP_WIDTH, MLP_DEPTH).to(DEVICE, DTYPE)
                swap_idx = model.swap_index_vec()
                theta_0, dist_0 = prepare_fpi_init(model, x_tr, y_tr, swap_idx, seed)
                vec_to_params(model, theta_0)
                ev0 = eval_model_snapshot(model, x_tr, y_tr, x_te, y_te)

                g_b = torch.Generator(device="cpu").manual_seed(12900 + seed)
                batches = []
                for _ in range(N_STEPS):
                    idx = torch.randperm(x_tr.shape[0], generator=g_b)[:BATCH_SIZE].to(DEVICE)
                    batches.append((x_tr[idx], y_tr[idx]))

                ran_any_tau = False
                for tau in TAUS:
                    run_key = f"{ds_name}_{arch}_s{seed}_tau{tau}"
                    if run_key in completed_keys:
                        print(f"  [Skip] {run_key}")
                        continue
                    ran_any_tau = True
                    t_blk = time.time()
                    tau_metrics, tau_curves = [], []
                    for eta in ETAS:
                        meta = {
                            "exp_id": EXP_ID, "mode": "smoke" if FAST_SMOKE else "full",
                            "dataset": ds_name, "arch": arch, "activation": act, "param_scheme": "CompleteP",
                            "seed": seed, "tau": int(tau), "eta": float(eta), "wd": float(WD),
                            "delta_perp": float(DELTA_PERP), "run_key": run_key,
                        }
                        res = run_delayed_sgd(model, theta_0, dist_0, swap_idx, batches, x_tr, y_tr, x_te, y_te, ev0, tau, eta, meta)
                        tau_curves.extend(res["curves"])
                        ev = res["final_ev"]
                        tau_metrics.append({
                            **meta, "dist_0": dist_0, "dist_T": res["dist_T"],
                            "dist_Fpi_ratio": res["dist_Fpi_ratio"], "train_ce": ev["train_ce"],
                            "train_acc": ev["train_acc"], "test_ce": ev["test_ce"], "test_acc": ev["test_acc"],
                            "gen_gap_acc": ev["gen_gap_acc"], "margin_p10": ev["margin_p10"],
                            "C_param_norm": res["C_param_norm"], "identical_ctrl": res["identical_ctrl"],
                            "diverged": res["diverged"], "wall_time_sec": float(time.time() - t_blk),
                        })
                        if seed == 0:
                            tag = f"{ds_name}_{arch}_tau{tau}_eta{eta:g}"
                            traj_store[f"{tag}_loss"] = res["loss_traj"]
                            traj_store[f"{tag}_margin"] = res["margin_traj"]

                    stable_etas = [m["eta"] for m in tau_metrics if (not m["diverged"]) and m["dist_Fpi_ratio"] < 1.0]
                    eta_crit_est = max(stable_etas) if stable_etas else 0.0
                    for m in tau_metrics:
                        m["eta_crit_est"] = float(eta_crit_est)
                    ratios_str = " ".join("X" if m["diverged"] else f"{m['dist_Fpi_ratio']:.2f}" for m in tau_metrics)
                    print(f"  [{ds_name:12s} {arch:22s} s{seed} tau={tau}] eta_crit={eta_crit_est:.3f} | ratios=[{ratios_str}]")

                    all_metrics.extend(tau_metrics)
                    all_curves.extend(tau_curves)
                    completed_keys.add(run_key)
                    append_checkpoint_records(tau_metrics, tau_curves)

                if seed == 0 and ran_any_tau and not FAST_SMOKE:
                    np.savez_compressed(traj_path, **traj_store)

    with open(os.path.join(RESULTS_DIR, f"metrics_{EXP_ID}.jsonl"), "w") as f:
        for r in all_metrics:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(RESULTS_DIR, f"learning_curves_{EXP_ID}.jsonl"), "w") as f:
        for r in all_curves:
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(traj_path, **traj_store)
    plot_summary(all_metrics, os.path.join(RESULTS_DIR, f"{EXP_ID}_summary.png"))
    print_kill_criteria(all_metrics)
    print(f"\nCompleted {EXP_ID} in {time.time() - t0:.1f}s. Saved {len(all_metrics)} metric rows, {len(all_curves)} curve rows.")


if __name__ == "__main__":
    run_exp125()
