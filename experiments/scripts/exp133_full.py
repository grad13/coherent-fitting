import json
import math
import os
import random
import tempfile
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# exp112 (Stage 3 Mainstream):
#   Part A (Vision, CIFAR-100):
#     - ResNet34_GN (and ResNet34_BN check) batch multiplier k in {1, 2, 4, 8}
#       comparing Linear (eta ~ k), Sqrt (eta ~ k^{1/2}), Quartic (eta ~ k^{1/4})
#     - Warmup vs No-Warmup (Cosine c^4 holonomy quenching)
#   Part B (Sequence/LM, Byte-Level Text):
#     - Pre-LN ReLU-FFN Causal Transformer LM (6L, d=256, h=4 in full mode)
#     - Warmup vs No-Warmup (Cosine c^4 quenching)
#     - SGD vs SGDM vs AdamW stateful holonomy amplification (exp39)
# Scale: Stage 3 (Mainstream) | Pre-registered Kill Criteria K1-K4
# ==============================================================================

EXP_ID = "exp133"
RESULTS_DIR = "results"
CKPT_PATH = os.path.join(RESULTS_DIR, f"checkpoints_{EXP_ID}.jsonl")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

SEEDS = [0, 1]
N_TRAIN = 16384
N_TEST = 4096
BASE_BATCH = 64
K_MULTS = [1, 2, 4, 8]
BN_K_MULTS = [1, 8]
RESNET_BASE = 64
VISION_EPOCHS = 15
WARMUP_VISION_EPOCHS = 15
# Transformer LM (full realistic)
LM_LAYERS = 6
LM_D_MODEL = 256
LM_HEADS = 4
LM_SEQ_LEN = 128
LM_BATCH = 32
LM_STEPS = 600
LM_LOG_EVERY = 100
LM_EVAL_BATCHES = 16

LR_BASE_VISION = 0.05
WD_VISION = 5e-4
WARMUP_FRAC = 0.15
LM_VOCAB = 256
LM_WD = 1e-2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_checkpoints():
    """Self-contained per-run resume loader from results/checkpoints_{EXP_ID}.jsonl."""
    all_metrics, all_curves = [], []
    if not os.path.isfile(CKPT_PATH):
        return all_metrics, all_curves, set()
    with open(CKPT_PATH, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rtype = rec.pop("record_type", None)
            if rtype == "metric":
                all_metrics.append(rec)
            elif rtype == "curve":
                all_curves.append(rec)
    completed_keys = {r["run_key"] for r in all_metrics if "run_key" in r}
    all_curves = [c for c in all_curves if c.get("run_key") in completed_keys]
    if completed_keys:
        print(f"Resuming {EXP_ID}: restored {len(completed_keys)} completed runs from {CKPT_PATH}")
    return all_metrics, all_curves, completed_keys


def flush_run_checkpoint(run_key: str, run_curves: list, metric_row: dict, all_metrics: list, all_curves: list, completed_keys: set) -> None:
    for c in run_curves:
        c["run_key"] = run_key
    metric_row["run_key"] = run_key
    all_curves.extend(run_curves)
    all_metrics.append(metric_row)
    completed_keys.add(run_key)
    with open(CKPT_PATH, "a") as f:
        for c in run_curves:
            rec = dict(c)
            rec["record_type"] = "curve"
            f.write(json.dumps(rec) + "\n")
        mrec = dict(metric_row)
        mrec["record_type"] = "metric"
        f.write(json.dumps(mrec) + "\n")
        f.flush()


def load_cifar100(seed: int = 0):
    """Fixed 2*x - 1 scaling; zero global dataset statistics."""
    num_classes = 100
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


def load_byte_text_corpus(seed: int = 0):
    """Load ./data/wikitext2_raw.txt or TinyShakespeare into ./data/, with deterministic offline fallback."""
    data_root = "./data"
    os.makedirs(data_root, exist_ok=True)
    wiki_path = os.path.join(data_root, "wikitext2_raw.txt")
    shk_path = os.path.join(data_root, "tinyshakespeare.txt")

    text_bytes = None
    ds_name = "ByteText_Fallback"
    if os.path.isfile(wiki_path) and os.path.getsize(wiki_path) > 10000:
        with open(wiki_path, "rb") as f:
            text_bytes = f.read()
        ds_name = "WikiText2_Byte"
    elif os.path.isfile(shk_path) and os.path.getsize(shk_path) > 10000:
        with open(shk_path, "rb") as f:
            text_bytes = f.read()
        ds_name = "TinyShakespeare_Byte"
    else:
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                text_bytes = resp.read()
            with open(shk_path, "wb") as f:
                f.write(text_bytes)
            ds_name = "TinyShakespeare_Byte"
        except Exception:
            # Clean deterministic hierarchical byte-text fallback if offline
            rng = np.random.default_rng(11299)
            phrases = [
                b"First Citizen: Before we proceed any further, hear me speak.\n",
                b"All: Speak, speak. You are all resolved rather to die than to famish?\n",
                b"Menenius: What work is this, my countrymen? Where go you with bats and clubs?\n",
                b"Discrete holonomy governs finite-step stochastic gradient descent curvature.\n",
                b"Quartic batch scaling preserves stability across large mini-batch regimes.\n",
            ]
            buf = bytearray()
            for _ in range(4000):
                buf.extend(phrases[int(rng.integers(0, len(phrases)))])
            text_bytes = bytes(buf)
            ds_name = "ByteText_Fallback"

    arr = np.frombuffer(text_bytes, dtype=np.uint8).astype(np.int64)
    # Cap length for fast indexing while keeping rich corpus
    arr = arr[:1200000]
    split = int(0.9 * len(arr))
    return torch.tensor(arr[:split], dtype=torch.long), torch.tensor(arr[split:], dtype=torch.long), ds_name


def sample_lm_batch(tokens: torch.Tensor, batch_size: int, seq_len: int, g: torch.Generator):
    max_start = tokens.shape[0] - seq_len - 1
    starts = torch.randint(0, max(1, max_start), (batch_size,), generator=g)
    xs = torch.stack([tokens[s : s + seq_len] for s in starts], dim=0).to(DEVICE)
    ys = torch.stack([tokens[s + 1 : s + 1 + seq_len] for s in starts], dim=0).to(DEVICE)
    return xs, ys


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    flip_mask = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)
    x_pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (1,), device=x.device).item()
    dx = torch.randint(0, 9, (1,), device=x.device).item()
    return x_pad[:, :, dy : dy + h, dx : dx + w]


def _make_norm(norm_type: str, channels: int) -> nn.Module:
    if norm_type == "bn":
        return nn.BatchNorm2d(channels)
    groups = min(8, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, norm_type: str = "gn"):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.n1 = _make_norm(norm_type, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.n2 = _make_norm(norm_type, out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _make_norm(norm_type, out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.n1(self.conv1(x)))
        out = self.n2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class ResNet34(nn.Module):
    """CIFAR-stem ResNet-34 ([3, 4, 6, 3] BasicBlocks), strictly ReLU."""

    def __init__(self, num_classes: int = 100, base_width: int = 64, norm_type: str = "gn"):
        super().__init__()
        self.in_ch = base_width
        self.norm_type = norm_type
        self.conv1 = nn.Conv2d(3, base_width, kernel_size=3, stride=1, padding=1, bias=False)
        self.n1 = _make_norm(norm_type, base_width)
        self.layer1 = self._make_layer(base_width, 3, stride=1)
        self.layer2 = self._make_layer(base_width * 2, 4, stride=2)
        self.layer3 = self._make_layer(base_width * 4, 6, stride=2)
        self.layer4 = self._make_layer(base_width * 8, 3, stride=2)
        self.fc = nn.Linear(base_width * 8, num_classes)

    def _make_layer(self, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.in_ch, out_ch, stride=stride, norm_type=self.norm_type)]
        self.in_ch = out_ch
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_ch, out_ch, stride=1, norm_type=self.norm_type))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.n1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = out.mean(dim=(2, 3))
        return self.fc(out)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y)


class PreLNReLUTransformerBlock(nn.Module):
    """Pre-LN Causal Transformer block with strictly ReLU FFN."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        h = self.ln2(x)
        x = x + self.fc2(F.relu(self.fc1(h)))
        return x


class PreLNReLUTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, n_layers: int, d_model: int, n_heads: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([PreLNReLUTransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def params_to_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def vec_to_params(model: nn.Module, vec: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[offset : offset + n].view_as(p))
            offset += n


def save_buffers(model: nn.Module) -> dict:
    return {k: v.clone() for k, v in model.named_buffers()}


def restore_buffers(model: nn.Module, bufs: dict) -> None:
    with torch.no_grad():
        for k, v in model.named_buffers():
            if k in bufs:
                v.copy_(bufs[k])


def compute_ce_grad(model: nn.Module, theta: torch.Tensor, xb: torch.Tensor, yb: torch.Tensor, is_lm: bool = False) -> torch.Tensor:
    vec_to_params(model, theta)
    model.zero_grad(set_to_none=True)
    logits = model(xb)
    if is_lm:
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
    else:
        loss = F.cross_entropy(logits, yb)
    loss.backward()
    return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])


def sgd_step_vec(model: nn.Module, theta: torch.Tensor, xb: torch.Tensor, yb: torch.Tensor, lr: float, wd: float, is_lm: bool = False) -> torch.Tensor:
    g = compute_ce_grad(model, theta, xb, yb, is_lm=is_lm)
    return theta * (1.0 - lr * wd) - lr * g


def measure_holonomy(
    model: nn.Module,
    theta: torch.Tensor,
    b1: tuple,
    b2: tuple,
    b3: tuple,
    x_probe: torch.Tensor,
    lr: float,
    wd: float,
    is_lm: bool = False,
) -> dict:
    """Measure 2-step & 3-step SGD holonomy + exact identical_ctrl == 0.0."""
    saved_bufs = save_buffers(model)
    model.eval()
    x1, y1 = b1
    x2, y2 = b2
    x3, y3 = b3

    g1 = compute_ce_grad(model, theta, x1, y1, is_lm=is_lm)
    g2 = compute_ce_grad(model, theta, x2, y2, is_lm=is_lm)
    g3 = compute_ce_grad(model, theta, x3, y3, is_lm=is_lm)

    th1 = theta * (1.0 - lr * wd) - lr * g1
    th21 = sgd_step_vec(model, th1, x2, y2, lr, wd, is_lm=is_lm)

    th2 = theta * (1.0 - lr * wd) - lr * g2
    th12 = sgd_step_vec(model, th2, x1, y1, lr, wd, is_lm=is_lm)

    d1 = (th1 - theta).norm().item()
    d2 = (th2 - theta).norm().item()
    c_param_raw = (th21 - th12).norm().item()
    c_param_norm = c_param_raw / (d1 + d2 + 1e-12)

    with torch.no_grad():
        vec_to_params(model, th21)
        f21 = model(x_probe)
        vec_to_params(model, th12)
        f12 = model(x_probe)
        c_func_raw = (f21 - f12).norm().item() / math.sqrt(float(x_probe.shape[0]))
        c_func_norm = c_func_raw / ((f21.norm().item() + f12.norm().item()) / (2.0 * math.sqrt(float(x_probe.shape[0]))) + 1e-12)

    th321 = sgd_step_vec(model, th21, x3, y3, lr, wd, is_lm=is_lm)
    th3 = theta * (1.0 - lr * wd) - lr * g3
    th23 = sgd_step_vec(model, th3, x2, y2, lr, wd, is_lm=is_lm)
    th123 = sgd_step_vec(model, th23, x1, y1, lr, wd, is_lm=is_lm)
    loop_hol = (th321 - th123).norm().item() / (d1 + d2 + (th3 - theta).norm().item() + 1e-12)

    th11_a = sgd_step_vec(model, th1, x1, y1, lr, wd, is_lm=is_lm)
    th11_b = sgd_step_vec(model, th1, x1, y1, lr, wd, is_lm=is_lm)
    identical_ctrl_raw = (th11_a - th11_b).norm().item()
    identical_ctrl = identical_ctrl_raw / (2.0 * d1 + 1e-12)

    restore_buffers(model, saved_bufs)
    vec_to_params(model, theta)
    model.train()
    return {
        "C_param_raw": c_param_raw,
        "C_param_norm": c_param_norm,
        "C_func_raw": c_func_raw,
        "C_func_norm": c_func_norm,
        "loop_hol": loop_hol,
        "identical_ctrl": identical_ctrl,
        "identical_ctrl_raw": identical_ctrl_raw,
    }


def measure_stateful_opt_holonomy(
    model: nn.Module,
    theta: torch.Tensor,
    opt_kind: str,
    m_buf: torch.Tensor,
    v_buf: torch.Tensor,
    step_t: int,
    b1: tuple,
    b2: tuple,
    lr: float,
    wd: float,
) -> float:
    """Measure stateful 2-step commutator ||Phi_opt(B2) o Phi_opt(B1) - Phi_opt(B1) o Phi_opt(B2)|| / (d1+d2)."""
    saved_bufs = save_buffers(model)
    model.eval()
    x1, y1 = b1
    x2, y2 = b2

    def _one_opt_step(th, mb, vb, st, xb, yb):
        g = compute_ce_grad(model, th, xb, yb, is_lm=True)
        st_new = st + 1
        if opt_kind == "SGD":
            th_new = th * (1.0 - lr * wd) - lr * g
            return th_new, mb, vb, st_new
        if opt_kind == "SGDM":
            mb_new = 0.9 * mb + g
            th_new = th * (1.0 - lr * wd) - lr * mb_new
            return th_new, mb_new, vb, st_new
        # AdamW
        mb_new = 0.9 * mb + 0.1 * g
        vb_new = 0.999 * vb + 0.001 * (g * g)
        m_hat = mb_new / (1.0 - 0.9 ** st_new)
        v_hat = vb_new / (1.0 - 0.999 ** st_new)
        th_new = th * (1.0 - lr * wd) - lr * m_hat / (torch.sqrt(v_hat) + 1e-8)
        return th_new, mb_new, vb_new, st_new

    th1, m1, v1, s1 = _one_opt_step(theta, m_buf.clone(), v_buf.clone(), step_t, x1, y1)
    th21, _, _, _ = _one_opt_step(th1, m1, v1, s1, x2, y2)

    th2, m2, v2, s2 = _one_opt_step(theta, m_buf.clone(), v_buf.clone(), step_t, x2, y2)
    th12, _, _, _ = _one_opt_step(th2, m2, v2, s2, x1, y1)

    d1 = (th1 - theta).norm().item()
    d2 = (th2 - theta).norm().item()
    c_opt_norm = (th21 - th12).norm().item() / (d1 + d2 + 1e-12)

    restore_buffers(model, saved_bufs)
    vec_to_params(model, theta)
    model.train()
    return float(c_opt_norm)


@torch.no_grad()
def evaluate_vision(model: nn.Module, x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor, batch_size: int = 256) -> dict:
    model.eval()
    tr_losses = []
    tr_ok = 0
    for i in range(0, x_tr.shape[0], batch_size):
        logits = model(x_tr[i : i + batch_size])
        yb = y_tr[i : i + batch_size]
        tr_losses.append(F.cross_entropy(logits, yb, reduction="none"))
        tr_ok += int((logits.argmax(dim=1) == yb).sum().item())
    tr_loss_all = torch.cat(tr_losses)
    train_ce = float(tr_loss_all.mean().item())
    train_acc = tr_ok / float(x_tr.shape[0])

    te_losses = []
    te_ok = 0
    for i in range(0, x_te.shape[0], batch_size):
        logits = model(x_te[i : i + batch_size])
        yb = y_te[i : i + batch_size]
        te_losses.append(F.cross_entropy(logits, yb, reduction="none"))
        te_ok += int((logits.argmax(dim=1) == yb).sum().item())
    test_ce = float(torch.cat(te_losses).mean().item())
    test_acc = te_ok / float(x_te.shape[0])
    diverged = bool((not math.isfinite(train_ce)) or (not math.isfinite(test_ce)) or train_ce > 1e3)
    model.train()
    return {
        "train_ce": train_ce,
        "train_acc": train_acc,
        "test_ce": test_ce,
        "test_acc": test_acc,
        "gen_gap_acc": train_acc - test_acc,
        "diverged": diverged,
        "memorized_reached": bool(train_acc >= 0.99),
        "tr_loss_f16": tr_loss_all.detach().cpu().numpy().astype(np.float16),
    }


@torch.no_grad()
def evaluate_lm(
    model: nn.Module,
    tr_tok: torch.Tensor,
    te_tok: torch.Tensor,
    seed: int = 0,
    batch_size: int = LM_BATCH,
    seq_len: int = LM_SEQ_LEN,
    vocab_size: int = LM_VOCAB,
    eval_batches: int = LM_EVAL_BATCHES,
) -> dict:
    model.eval()
    g_tr = torch.Generator(device="cpu").manual_seed(5000 + seed)
    g_te = torch.Generator(device="cpu").manual_seed(6000 + seed)

    tr_losses = []
    tr_ok = 0
    tr_tot = 0
    for _ in range(eval_batches):
        xb, yb = sample_lm_batch(tr_tok, batch_size, seq_len, g_tr)
        logits = model(xb)
        per_tok = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1), reduction="none")
        tr_losses.append(per_tok)
        tr_ok += int((logits.argmax(dim=-1) == yb).sum().item())
        tr_tot += yb.numel()
    tr_loss_all = torch.cat(tr_losses)
    train_ce = float(tr_loss_all.mean().item())
    train_acc = tr_ok / float(tr_tot)

    te_losses = []
    te_ok = 0
    te_tot = 0
    for _ in range(eval_batches):
        xb, yb = sample_lm_batch(te_tok, batch_size, seq_len, g_te)
        logits = model(xb)
        te_losses.append(F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1), reduction="none"))
        te_ok += int((logits.argmax(dim=-1) == yb).sum().item())
        te_tot += yb.numel()
    test_ce = float(torch.cat(te_losses).mean().item())
    test_acc = te_ok / float(te_tot)
    diverged = bool((not math.isfinite(train_ce)) or (not math.isfinite(test_ce)) or train_ce > 1e3)
    ppl = float(math.exp(min(test_ce, 20.0))) if math.isfinite(test_ce) else float("inf")
    model.train()
    return {
        "train_ce": train_ce,
        "train_acc": train_acc,
        "test_ce": test_ce,
        "test_acc": test_acc,
        "test_ppl": ppl,
        "diverged": diverged,
        "memorized_reached": bool(train_acc >= 0.99),
        "tr_loss_f16": tr_loss_all[: min(4096, tr_loss_all.shape[0])].detach().cpu().numpy().astype(np.float16),
    }


def schedule_lr(base_lr: float, step: int, total_steps: int, use_warmup: bool) -> float:
    warm_steps = max(1, int(total_steps * WARMUP_FRAC))
    if use_warmup and step <= warm_steps:
        return base_lr * (float(step) / float(warm_steps))
    prog = float(max(0, step - (warm_steps if use_warmup else 0))) / float(max(1, total_steps - (warm_steps if use_warmup else 0)))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def run_part_a(all_metrics: list, all_curves: list, traj_store: dict, completed_keys: set) -> None:
    print("\n--- Part A: Vision ResNet34_GN/BN B_crit Quartic Scaling & Warmup Quenching (CIFAR-100) ---")
    for seed in SEEDS:
        x_tr, y_tr, x_te, y_te, num_classes = load_cifar100(seed=seed)
        x_probe = x_te[: min(32, x_te.shape[0])]

        # A1: Batch multiplier scaling on ResNet34_GN + ResNet34_BN check
        a1_configs = []
        for k in K_MULTS:
            if k == 1:
                a1_configs.append(("ResNet34_GN", "gn", k, "base_k1", LR_BASE_VISION))
            else:
                a1_configs.append(("ResNet34_GN", "gn", k, "linear", LR_BASE_VISION * float(k)))
                a1_configs.append(("ResNet34_GN", "gn", k, "sqrt", LR_BASE_VISION * math.sqrt(float(k))))
                a1_configs.append(("ResNet34_GN", "gn", k, "quartic", LR_BASE_VISION * (float(k) ** 0.25)))
        for k in BN_K_MULTS:
            if k == 1:
                a1_configs.append(("ResNet34_BN", "bn", k, "base_k1", LR_BASE_VISION))
            else:
                a1_configs.append(("ResNet34_BN", "bn", k, "linear", LR_BASE_VISION * float(k)))
                a1_configs.append(("ResNet34_BN", "bn", k, "quartic", LR_BASE_VISION * (float(k) ** 0.25)))

        for arch, norm_type, k, rule, lr in a1_configs:
            arm_name = f"k{k}_{rule}"
            run_key = f"A1_bcrit_scaling|CIFAR100|{arch}|{arm_name}|{seed}"
            if run_key in completed_keys:
                print(f"  [SKIP resumed] {run_key}")
                continue
            t_start = time.time()
            set_seed(seed)
            model = ResNet34(num_classes=num_classes, base_width=RESNET_BASE, norm_type=norm_type).to(DEVICE, DTYPE)
            theta = params_to_vec(model)
            bs = min(BASE_BATCH * k, N_TRAIN // 2)
            n_batches = max(1, N_TRAIN // bs)
            run_curves = []
            best_te = 0.0
            diverged = False
            rel_step = 0.0

            for epoch in range(1, VISION_EPOCHS + 1):
                perm = torch.randperm(N_TRAIN, device=DEVICE)
                for b in range(n_batches):
                    idx = perm[b * bs : (b + 1) * bs]
                    xb, yb = augment_batch(x_tr[idx]), y_tr[idx]
                    theta_new = sgd_step_vec(model, theta, xb, yb, lr, WD_VISION, is_lm=False)
                    if not torch.isfinite(theta_new).all():
                        diverged = True
                        break
                    rel_step = (theta_new - theta).norm().item() / (theta.norm().item() + 1e-12)
                    theta = theta_new
                if diverged:
                    break

                if epoch in (1, max(1, VISION_EPOCHS // 2), VISION_EPOCHS):
                    vec_to_params(model, theta)
                    ev = evaluate_vision(model, x_tr, y_tr, x_te, y_te)
                    best_te = max(best_te, ev["test_acc"])
                    b1 = (x_tr[:bs], y_tr[:bs])
                    b2 = (x_tr[bs : 2 * bs], y_tr[bs : 2 * bs])
                    b3 = (x_tr[min(2 * bs, N_TRAIN - bs) : min(3 * bs, N_TRAIN)], y_tr[min(2 * bs, N_TRAIN - bs) : min(3 * bs, N_TRAIN)])
                    hol = measure_holonomy(model, theta, b1, b2, b3, x_probe, lr, WD_VISION, is_lm=False)
                    row = {
                        "exp_id": EXP_ID,
                        "part": "A1_bcrit_scaling",
                        "regime": "mainstream",
                        "dataset": "CIFAR100",
                        "arch": arch,
                        "arm": arm_name,
                        "k_mult": k,
                        "batch_size": bs,
                        "scaling_rule": rule,
                        "seed": seed,
                        "epoch": epoch,
                        "step": epoch * n_batches,
                        "lr": lr,
                        "wd": WD_VISION,
                        "rel_step_norm": rel_step,
                        **{kk: vv for kk, vv in ev.items() if kk != "tr_loss_f16"},
                        **hol,
                    }
                    run_curves.append(row)
                    if epoch == VISION_EPOCHS:
                        m_row = dict(row)
                        m_row["best_test_acc"] = best_te
                        m_row["wall_time_sec"] = round(time.time() - t_start, 2)
                        flush_run_checkpoint(run_key, run_curves, m_row, all_metrics, all_curves, completed_keys)
                        traj_store[f"A1_{arch}_{arm_name}_s{seed}"] = ev["tr_loss_f16"]
                        print(f"  [A1] {arch:11s} {arm_name:12s} s{seed}: te={ev['test_acc']:.3f} C_param={hol['C_param_norm']:.4f} div={ev['diverged']}")

            if diverged:
                m_row = {
                    "exp_id": EXP_ID,
                    "part": "A1_bcrit_scaling",
                    "regime": "mainstream",
                    "dataset": "CIFAR100",
                    "arch": arch,
                    "arm": arm_name,
                    "k_mult": k,
                    "batch_size": bs,
                    "scaling_rule": rule,
                    "seed": seed,
                    "epoch": epoch,
                    "step": epoch * n_batches,
                    "lr": lr,
                    "wd": WD_VISION,
                    "rel_step_norm": float("nan"),
                    "train_ce": float("inf"),
                    "train_acc": 0.0,
                    "test_ce": float("inf"),
                    "test_acc": 0.0,
                    "gen_gap_acc": 0.0,
                    "diverged": True,
                    "memorized_reached": False,
                    "C_param_raw": float("inf"),
                    "C_param_norm": float("inf"),
                    "C_func_raw": float("inf"),
                    "C_func_norm": float("inf"),
                    "loop_hol": float("inf"),
                    "identical_ctrl": 0.0,
                    "best_test_acc": best_te,
                    "wall_time_sec": round(time.time() - t_start, 2),
                }
                flush_run_checkpoint(run_key, run_curves, m_row, all_metrics, all_curves, completed_keys)
                print(f"  [A1] {arch:11s} {arm_name:12s} s{seed}: DIVERGED at epoch {epoch}")

        # A2: Warmup vs No-Warmup on ResNet34_GN (and BN check) at large batch k=4
        bs_w = min(BASE_BATCH * 4, N_TRAIN // 2)
        n_batches_w = max(1, N_TRAIN // bs_w)
        total_steps_w = WARMUP_VISION_EPOCHS * n_batches_w
        peak_lr_w = LR_BASE_VISION * 3.0  # high peak LR where warmup quenching matters
        for arch, norm_type in [("ResNet34_GN", "gn"), ("ResNet34_BN", "bn")]:
            for arm_name, use_warmup in [("Warmup_Cosine", True), ("NoWarmup_Cosine", False)]:
                run_key = f"A2_vision_warmup|CIFAR100|{arch}|{arm_name}|{seed}"
                if run_key in completed_keys:
                    print(f"  [SKIP resumed] {run_key}")
                    continue
                t_start = time.time()
                set_seed(seed)
                model = ResNet34(num_classes=num_classes, base_width=RESNET_BASE, norm_type=norm_type).to(DEVICE, DTYPE)
                theta = params_to_vec(model)
                run_curves = []
                best_te = 0.0
                early_c_param = float("nan")
                diverged = False
                gstep = 0
                rel_step = 0.0

                for epoch in range(1, WARMUP_VISION_EPOCHS + 1):
                    perm = torch.randperm(N_TRAIN, device=DEVICE)
                    for b in range(n_batches_w):
                        gstep += 1
                        lr_now = schedule_lr(peak_lr_w, gstep, total_steps_w, use_warmup)
                        idx = perm[b * bs_w : (b + 1) * bs_w]
                        xb, yb = augment_batch(x_tr[idx]), y_tr[idx]
                        theta_new = sgd_step_vec(model, theta, xb, yb, lr_now, WD_VISION, is_lm=False)
                        if not torch.isfinite(theta_new).all():
                            diverged = True
                            break
                        rel_step = (theta_new - theta).norm().item() / (theta.norm().item() + 1e-12)
                        theta = theta_new
                    if diverged:
                        break

                    if epoch in (1, max(1, WARMUP_VISION_EPOCHS // 2), WARMUP_VISION_EPOCHS):
                        vec_to_params(model, theta)
                        ev = evaluate_vision(model, x_tr, y_tr, x_te, y_te)
                        best_te = max(best_te, ev["test_acc"])
                        b1 = (x_tr[:bs_w], y_tr[:bs_w])
                        b2 = (x_tr[bs_w : 2 * bs_w], y_tr[bs_w : 2 * bs_w])
                        b3 = (x_tr[min(2 * bs_w, N_TRAIN - bs_w) : min(3 * bs_w, N_TRAIN)], y_tr[min(2 * bs_w, N_TRAIN - bs_w) : min(3 * bs_w, N_TRAIN)])
                        lr_eval = schedule_lr(peak_lr_w, gstep, total_steps_w, use_warmup)
                        hol = measure_holonomy(model, theta, b1, b2, b3, x_probe, lr_eval, WD_VISION, is_lm=False)
                        if epoch == 1:
                            early_c_param = hol["C_param_norm"]
                        row = {
                            "exp_id": EXP_ID,
                            "part": "A2_vision_warmup",
                            "regime": "mainstream",
                            "dataset": "CIFAR100",
                            "arch": arch,
                            "arm": arm_name,
                            "use_warmup": use_warmup,
                            "seed": seed,
                            "epoch": epoch,
                            "step": gstep,
                            "lr": lr_eval,
                            "wd": WD_VISION,
                            "rel_step_norm": rel_step,
                            **{kk: vv for kk, vv in ev.items() if kk != "tr_loss_f16"},
                            **hol,
                        }
                        run_curves.append(row)
                        if epoch == WARMUP_VISION_EPOCHS:
                            m_row = dict(row)
                            m_row["early_C_param_norm"] = early_c_param
                            m_row["best_test_acc"] = best_te
                            m_row["wall_time_sec"] = round(time.time() - t_start, 2)
                            flush_run_checkpoint(run_key, run_curves, m_row, all_metrics, all_curves, completed_keys)
                            traj_store[f"A2_{arch}_{arm_name}_s{seed}"] = ev["tr_loss_f16"]
                            print(f"  [A2] {arch:11s} {arm_name:15s} s{seed}: te={ev['test_acc']:.3f} early_C={early_c_param:.4f}")


def run_part_b(all_metrics: list, all_curves: list, traj_store: dict, completed_keys: set) -> None:
    print("\n--- Part B: Pre-LN ReLU-FFN Transformer LM (Warmup Quenching & SGD/SGDM/AdamW Holonomy) ---")
    for seed in SEEDS:
        tr_tok, te_tok, ds_name = load_byte_text_corpus(seed=seed)
        g_probe = torch.Generator(device="cpu").manual_seed(8000 + seed)
        b1 = sample_lm_batch(tr_tok, LM_BATCH, LM_SEQ_LEN, g_probe)
        b2 = sample_lm_batch(tr_tok, LM_BATCH, LM_SEQ_LEN, g_probe)
        b3 = sample_lm_batch(tr_tok, LM_BATCH, LM_SEQ_LEN, g_probe)
        x_probe, _ = sample_lm_batch(te_tok, min(16, LM_BATCH), LM_SEQ_LEN, g_probe)

        # B1: Warmup vs No-Warmup (AdamW Cosine c^4 quenching)
        for arm_name, use_warmup in [("Warmup_Cosine", True), ("NoWarmup_Cosine", False)]:
            run_key = f"B1_lm_warmup|{ds_name}|PreLN_ReLU_Transformer|{arm_name}|{seed}"
            if run_key in completed_keys:
                print(f"  [SKIP resumed] {run_key}")
                continue
            t_start = time.time()
            set_seed(seed)
            model = PreLNReLUTransformerLM(LM_VOCAB, LM_SEQ_LEN, LM_LAYERS, LM_D_MODEL, LM_HEADS).to(DEVICE, DTYPE)
            theta = params_to_vec(model)
            m_buf = torch.zeros_like(theta)
            v_buf = torch.zeros_like(theta)
            peak_lr = 1.5e-3
            g_step = torch.Generator(device="cpu").manual_seed(1121 + seed)
            run_curves = []
            early_c_param = float("nan")
            best_te = 0.0
            rel_step = 0.0

            for step in range(1, LM_STEPS + 1):
                lr_now = schedule_lr(peak_lr, step, LM_STEPS, use_warmup)
                xb, yb = sample_lm_batch(tr_tok, LM_BATCH, LM_SEQ_LEN, g_step)
                grad = compute_ce_grad(model, theta, xb, yb, is_lm=True)
                m_buf = 0.9 * m_buf + 0.1 * grad
                v_buf = 0.999 * v_buf + 0.001 * (grad * grad)
                m_hat = m_buf / (1.0 - 0.9 ** step)
                v_hat = v_buf / (1.0 - 0.999 ** step)
                theta_new = theta * (1.0 - lr_now * LM_WD) - lr_now * m_hat / (torch.sqrt(v_hat) + 1e-8)
                rel_step = (theta_new - theta).norm().item() / (theta.norm().item() + 1e-12)
                theta = theta_new

                if step == 1 or step % LM_LOG_EVERY == 0 or step == LM_STEPS:
                    vec_to_params(model, theta)
                    ev = evaluate_lm(model, tr_tok, te_tok, seed=seed)
                    best_te = max(best_te, ev["test_acc"])
                    hol = measure_holonomy(model, theta, b1, b2, b3, x_probe, lr_now, LM_WD, is_lm=True)
                    c_opt = measure_stateful_opt_holonomy(model, theta, "AdamW", m_buf, v_buf, step, b1, b2, lr_now, LM_WD)
                    if step == 1:
                        early_c_param = c_opt
                    row = {
                        "exp_id": EXP_ID,
                        "part": "B1_lm_warmup",
                        "regime": "mainstream",
                        "dataset": ds_name,
                        "arch": "PreLN_ReLU_Transformer",
                        "arm": arm_name,
                        "use_warmup": use_warmup,
                        "seed": seed,
                        "step": step,
                        "lr": lr_now,
                        "wd": LM_WD,
                        "rel_step_norm": rel_step,
                        "C_opt_param_norm": c_opt,
                        **{kk: vv for kk, vv in ev.items() if kk != "tr_loss_f16"},
                        **hol,
                    }
                    run_curves.append(row)
                    if step == LM_STEPS:
                        m_row = dict(row)
                        m_row["early_C_param_norm"] = early_c_param
                        m_row["best_test_acc"] = best_te
                        m_row["wall_time_sec"] = round(time.time() - t_start, 2)
                        flush_run_checkpoint(run_key, run_curves, m_row, all_metrics, all_curves, completed_keys)
                        traj_store[f"B1_LM_{arm_name}_s{seed}"] = ev["tr_loss_f16"]
                        print(f"  [B1] LM {arm_name:15s} s{seed}: te_ce={ev['test_ce']:.3f} te_acc={ev['test_acc']:.3f} early_C_opt={early_c_param:.4f}")

        # B2: SGD vs SGDM vs AdamW stateful holonomy amplification (exp39)
        opt_arms = [("SGD", 0.30), ("SGDM", 0.08), ("AdamW", 1.0e-3)]
        for opt_kind, lr_opt in opt_arms:
            run_key = f"B2_lm_opt_holonomy|{ds_name}|PreLN_ReLU_Transformer|{opt_kind}|{seed}"
            if run_key in completed_keys:
                print(f"  [SKIP resumed] {run_key}")
                continue
            t_start = time.time()
            set_seed(seed)
            model = PreLNReLUTransformerLM(LM_VOCAB, LM_SEQ_LEN, LM_LAYERS, LM_D_MODEL, LM_HEADS).to(DEVICE, DTYPE)
            theta = params_to_vec(model)
            m_buf = torch.zeros_like(theta)
            v_buf = torch.zeros_like(theta)
            g_step = torch.Generator(device="cpu").manual_seed(1122 + seed)
            run_curves = []
            best_te = 0.0
            rel_step = 0.0

            for step in range(1, LM_STEPS + 1):
                xb, yb = sample_lm_batch(tr_tok, LM_BATCH, LM_SEQ_LEN, g_step)
                grad = compute_ce_grad(model, theta, xb, yb, is_lm=True)
                if opt_kind == "SGD":
                    theta_new = theta * (1.0 - lr_opt * LM_WD) - lr_opt * grad
                elif opt_kind == "SGDM":
                    m_buf = 0.9 * m_buf + grad
                    theta_new = theta * (1.0 - lr_opt * LM_WD) - lr_opt * m_buf
                else:
                    m_buf = 0.9 * m_buf + 0.1 * grad
                    v_buf = 0.999 * v_buf + 0.001 * (grad * grad)
                    m_hat = m_buf / (1.0 - 0.9 ** step)
                    v_hat = v_buf / (1.0 - 0.999 ** step)
                    theta_new = theta * (1.0 - lr_opt * LM_WD) - lr_opt * m_hat / (torch.sqrt(v_hat) + 1e-8)
                rel_step = (theta_new - theta).norm().item() / (theta.norm().item() + 1e-12)
                theta = theta_new

                if step % LM_LOG_EVERY == 0 or step == LM_STEPS:
                    vec_to_params(model, theta)
                    ev = evaluate_lm(model, tr_tok, te_tok, seed=seed)
                    best_te = max(best_te, ev["test_acc"])
                    hol = measure_holonomy(model, theta, b1, b2, b3, x_probe, lr_opt, LM_WD, is_lm=True)
                    c_opt = measure_stateful_opt_holonomy(model, theta, opt_kind, m_buf, v_buf, step, b1, b2, lr_opt, LM_WD)
                    amp_ratio = float(c_opt / (hol["C_param_norm"] + 1e-12))
                    row = {
                        "exp_id": EXP_ID,
                        "part": "B2_lm_opt_holonomy",
                        "regime": "mainstream",
                        "dataset": ds_name,
                        "arch": "PreLN_ReLU_Transformer",
                        "arm": opt_kind,
                        "seed": seed,
                        "step": step,
                        "lr": lr_opt,
                        "wd": LM_WD,
                        "rel_step_norm": rel_step,
                        "C_opt_param_norm": c_opt,
                        "holonomy_amp_ratio": amp_ratio,
                        **{kk: vv for kk, vv in ev.items() if kk != "tr_loss_f16"},
                        **hol,
                    }
                    run_curves.append(row)
                    if step == LM_STEPS:
                        m_row = dict(row)
                        m_row["best_test_acc"] = best_te
                        m_row["wall_time_sec"] = round(time.time() - t_start, 2)
                        flush_run_checkpoint(run_key, run_curves, m_row, all_metrics, all_curves, completed_keys)
                        traj_store[f"B2_LM_{opt_kind}_s{seed}"] = ev["tr_loss_f16"]
                        print(
                            f"  [B2] LM {opt_kind:6s} s{seed}: te_ce={ev['test_ce']:.3f} "
                            f"C_sgd={hol['C_param_norm']:.4f} C_opt={c_opt:.4f} amp={amp_ratio:.2f}x"
                        )


def print_kill_criteria(all_metrics: list) -> None:
    print("\n=== PRE-REGISTERED KILL CRITERIA (K1-K4) ===")
    clean_rows = [m for m in all_metrics if m["arch"] in ("ResNet34_GN", "PreLN_ReLU_Transformer") and not m.get("diverged", False)]
    max_ctrl = max((m["identical_ctrl"] for m in clean_rows), default=0.0)
    k1 = "PASS" if max_ctrl < 1e-6 else "FALSIFIED"
    print(f"[K1 Exact Ctrl (GN+LM)] max identical_ctrl = {max_ctrl:.2e} -> {k1}")

    k_max = max(K_MULTS)
    sub_a1 = [m for m in all_metrics if m["part"] == "A1_bcrit_scaling" and m["arch"] == "ResNet34_GN" and m["k_mult"] == k_max]
    q_rows = [m for m in sub_a1 if m["scaling_rule"] == "quartic"]
    l_rows = [m for m in sub_a1 if m["scaling_rule"] == "linear"]
    s_rows = [m for m in sub_a1 if m["scaling_rule"] == "sqrt"]
    q_acc = float(np.mean([m["test_acc"] for m in q_rows])) if q_rows else 0.0
    l_acc = float(np.mean([m["test_acc"] for m in l_rows])) if l_rows else 0.0
    s_acc = float(np.mean([m["test_acc"] for m in s_rows])) if s_rows else 0.0
    q_div = any(m["diverged"] for m in q_rows)
    q_c = float(np.mean([m["C_param_norm"] for m in q_rows])) if q_rows else float("inf")
    l_c = float(np.mean([m["C_param_norm"] for m in l_rows])) if l_rows else float("inf")
    k2 = "PASS" if ((not q_div) and (q_c < l_c) and (q_acc >= l_acc)) else "FALSIFIED"
    print(f"[K2 Quartic B_crit k={k_max}] quartic_acc={q_acc:.3f} (C={q_c:.4f}) vs linear_acc={l_acc:.3f} (C={l_c:.4f}) | sqrt={s_acc:.3f} -> {k2}")

    sub_a2 = [m for m in all_metrics if m["part"] == "A2_vision_warmup" and m["arch"] == "ResNet34_GN"]
    sub_b1 = [m for m in all_metrics if m["part"] == "B1_lm_warmup"]
    a2_w = float(np.mean([m["early_C_param_norm"] for m in sub_a2 if m["arm"] == "Warmup_Cosine"])) if sub_a2 else float("nan")
    a2_nw = float(np.mean([m["early_C_param_norm"] for m in sub_a2 if m["arm"] == "NoWarmup_Cosine"])) if sub_a2 else float("nan")
    b1_w = float(np.mean([m["early_C_param_norm"] for m in sub_b1 if m["arm"] == "Warmup_Cosine"])) if sub_b1 else float("nan")
    b1_nw = float(np.mean([m["early_C_param_norm"] for m in sub_b1 if m["arm"] == "NoWarmup_Cosine"])) if sub_b1 else float("nan")
    k3 = "PASS" if (a2_w < a2_nw and b1_w < b1_nw) else "FALSIFIED"
    print(f"[K3 Warmup Quenching] Vision early_C: Warmup={a2_w:.4f} vs NoWarm={a2_nw:.4f} | LM early_C: Warmup={b1_w:.4f} vs NoWarm={b1_nw:.4f} -> {k3}")

    sub_b2 = [m for m in all_metrics if m["part"] == "B2_lm_opt_holonomy"]
    sgd_c = float(np.mean([m["C_opt_param_norm"] for m in sub_b2 if m["arm"] == "SGD"])) if sub_b2 else 0.0
    sgdm_c = float(np.mean([m["C_opt_param_norm"] for m in sub_b2 if m["arm"] == "SGDM"])) if sub_b2 else 0.0
    adam_c = float(np.mean([m["C_opt_param_norm"] for m in sub_b2 if m["arm"] == "AdamW"])) if sub_b2 else 0.0
    k4 = "PASS" if (abs(sgdm_c - sgd_c) > 1e-4 or abs(adam_c - sgd_c) > 1e-4) else "FALSIFIED"
    print(f"[K4 Optimizer Memory (exp39)] C_opt_param_norm: SGD={sgd_c:.4f} | SGDM={sgdm_c:.4f} | AdamW={adam_c:.4f} -> {k4}")


def plot_summary(all_metrics: list, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    ax = axes[0]
    sub_a1 = [m for m in all_metrics if m["part"] == "A1_bcrit_scaling" and m["arch"] == "ResNet34_GN"]
    for rule, marker in [("linear", "o"), ("sqrt", "s"), ("quartic", "^")]:
        ks = []
        accs = []
        for k in K_MULTS:
            rs = [m for m in sub_a1 if m["k_mult"] == k and (m["scaling_rule"] == rule or (k == 1 and m["scaling_rule"] == "base_k1"))]
            if rs:
                ks.append(k)
                accs.append(float(np.mean([m["test_acc"] for m in rs])))
        if ks:
            ax.plot(ks, accs, marker=marker, label=rule)
    ax.set_xlabel("Batch Multiplier k")
    ax.set_ylabel("CIFAR-100 Test Acc")
    ax.set_title("Part A1: ResNet34_GN Batch Scaling")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    sub_b1 = [m for m in all_metrics if m["part"] == "B1_lm_warmup"]
    arms_b1 = ["Warmup_Cosine", "NoWarmup_Cosine"]
    vals_b1 = [float(np.mean([m["early_C_param_norm"] for m in sub_b1 if m["arm"] == a])) for a in arms_b1]
    ax.bar(range(len(arms_b1)), vals_b1)
    ax.set_xticks(range(len(arms_b1)))
    ax.set_xticklabels(arms_b1, rotation=20, ha="right")
    ax.set_ylabel("Early C_opt_param_norm")
    ax.set_title("Part B1: LM Warmup Quenching")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    sub_b2 = [m for m in all_metrics if m["part"] == "B2_lm_opt_holonomy"]
    arms_b2 = ["SGD", "SGDM", "AdamW"]
    vals_b2 = [float(np.mean([m["C_opt_param_norm"] for m in sub_b2 if m["arm"] == a])) for a in arms_b2]
    ax.bar(range(len(arms_b2)), vals_b2)
    ax.set_xticks(range(len(arms_b2)))
    ax.set_xticklabels(arms_b2)
    ax.set_ylabel("Stateful C_opt_param_norm")
    ax.set_title("Part B2: Optimizer Holonomy (exp39)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_smoke() -> None:
    """Unconditional 1-2s pre-flight self-test with pairwise coprime prime dimensions.

    Covers Part A (ResNet34_GN + ResNet34_BN, augment_batch, holonomy, exact identical_ctrl < 1e-6)
    and Part B (PreLNReLUTransformerLM, warmup schedule, holonomy, exact identical_ctrl < 1e-6,
    stateful SGD/SGDM/AdamW holonomy), writing outputs strictly inside tempfile.TemporaryDirectory().
    """
    t0 = time.time()
    set_seed(133)

    # Part A Vision pairwise coprime prime dimensions: {2, 3, 5, 7, 11, 13, 17, 19, 23}
    base_w, c_in, b_vis = 2, 3, 5
    h_img, w_img, num_cls = 7, 11, 13
    b_probe_vis, n_te, n_tr = 17, 19, 23

    g_v = torch.Generator(device="cpu").manual_seed(13301)
    x_tr = (torch.rand(n_tr, c_in, h_img, w_img, generator=g_v, dtype=DTYPE) * 2.0 - 1.0).to(DEVICE)
    y_tr = torch.randint(0, num_cls, (n_tr,), generator=g_v).to(DEVICE)
    x_te = (torch.rand(n_te, c_in, h_img, w_img, generator=g_v, dtype=DTYPE) * 2.0 - 1.0).to(DEVICE)
    y_te = torch.randint(0, num_cls, (n_te,), generator=g_v).to(DEVICE)
    x_probe_vis = x_te[:b_probe_vis]
    b1_v = (x_tr[:b_vis], y_tr[:b_vis])
    b2_v = (x_tr[b_vis : 2 * b_vis], y_tr[b_vis : 2 * b_vis])
    b3_v = (x_tr[2 * b_vis : 3 * b_vis], y_tr[2 * b_vis : 3 * b_vis])

    model_gn = ResNet34(num_classes=num_cls, base_width=base_w, norm_type="gn").to(DEVICE, DTYPE)
    theta_gn = params_to_vec(model_gn)
    for step in range(1, 3):
        lr_s = schedule_lr(LR_BASE_VISION, step, 2, use_warmup=True)
        xb_aug = augment_batch(b1_v[0])
        theta_gn = sgd_step_vec(model_gn, theta_gn, xb_aug, b1_v[1], lr_s, WD_VISION, is_lm=False)
        assert torch.isfinite(theta_gn).all(), "Non-finite ResNet34_GN step"
    vec_to_params(model_gn, theta_gn)
    ev_gn = evaluate_vision(model_gn, x_tr, y_tr, x_te, y_te, batch_size=b_vis)
    assert math.isfinite(ev_gn["train_ce"]) and not ev_gn["diverged"], "Non-finite ResNet34_GN eval"
    hol_gn = measure_holonomy(model_gn, theta_gn, b1_v, b2_v, b3_v, x_probe_vis, LR_BASE_VISION, WD_VISION, is_lm=False)
    assert math.isfinite(hol_gn["C_param_norm"]) and math.isfinite(hol_gn["loop_hol"]), "Non-finite ResNet34_GN holonomy"
    assert hol_gn["identical_ctrl"] < 1e-6, f"ResNet34_GN identical_ctrl failed in smoke: {hol_gn['identical_ctrl']:.2e}"

    # Verify ResNet34_BN forward/backward + buffer save/restore
    model_bn = ResNet34(num_classes=num_cls, base_width=base_w, norm_type="bn").to(DEVICE, DTYPE)
    theta_bn = params_to_vec(model_bn)
    theta_bn = sgd_step_vec(model_bn, theta_bn, b1_v[0], b1_v[1], LR_BASE_VISION, WD_VISION, is_lm=False)
    assert torch.isfinite(theta_bn).all(), "Non-finite ResNet34_BN step"
    hol_bn = measure_holonomy(model_bn, theta_bn, b1_v, b2_v, b3_v, x_probe_vis, LR_BASE_VISION, WD_VISION, is_lm=False)
    assert math.isfinite(hol_bn["C_param_norm"]), "Non-finite ResNet34_BN holonomy"

    # Part B LM pairwise coprime prime dimensions: {2, 3, 5, 7, 11, 13, 17, 37, 53}
    # d_model = n_heads * head_dim = 3 * 5 = 15 (exact divisibility constraint)
    lm_layers_sm, lm_heads_sm, lm_head_dim_sm = 2, 3, 5
    lm_d_model_sm = lm_heads_sm * lm_head_dim_sm
    lm_batch_sm, lm_seq_sm, lm_probe_b, lm_vocab_sm = 7, 11, 13, 17
    lm_te_len, lm_tr_len = 37, 53

    g_l = torch.Generator(device="cpu").manual_seed(13302)
    tr_tok = torch.randint(0, lm_vocab_sm, (lm_tr_len,), generator=g_l, dtype=torch.long)
    te_tok = torch.randint(0, lm_vocab_sm, (lm_te_len,), generator=g_l, dtype=torch.long)
    b1_l = sample_lm_batch(tr_tok, lm_batch_sm, lm_seq_sm, g_l)
    b2_l = sample_lm_batch(tr_tok, lm_batch_sm, lm_seq_sm, g_l)
    b3_l = sample_lm_batch(tr_tok, lm_batch_sm, lm_seq_sm, g_l)
    x_probe_l, _ = sample_lm_batch(te_tok, lm_probe_b, lm_seq_sm, g_l)

    model_lm = PreLNReLUTransformerLM(lm_vocab_sm, lm_seq_sm, lm_layers_sm, lm_d_model_sm, lm_heads_sm).to(DEVICE, DTYPE)
    theta_lm = params_to_vec(model_lm)
    m_buf, v_buf = torch.zeros_like(theta_lm), torch.zeros_like(theta_lm)
    for step in range(1, 3):
        lr_l = schedule_lr(1.5e-3, step, 2, use_warmup=True)
        grad = compute_ce_grad(model_lm, theta_lm, b1_l[0], b1_l[1], is_lm=True)
        m_buf = 0.9 * m_buf + 0.1 * grad
        v_buf = 0.999 * v_buf + 0.001 * (grad * grad)
        m_hat = m_buf / (1.0 - 0.9 ** step)
        v_hat = v_buf / (1.0 - 0.999 ** step)
        theta_lm = theta_lm * (1.0 - lr_l * LM_WD) - lr_l * m_hat / (torch.sqrt(v_hat) + 1e-8)
        assert torch.isfinite(theta_lm).all(), "Non-finite Transformer LM step"

    vec_to_params(model_lm, theta_lm)
    ev_lm = evaluate_lm(
        model_lm, tr_tok, te_tok, seed=0,
        batch_size=lm_batch_sm, seq_len=lm_seq_sm, vocab_size=lm_vocab_sm, eval_batches=2,
    )
    assert math.isfinite(ev_lm["train_ce"]) and not ev_lm["diverged"], "Non-finite Transformer LM eval"
    hol_lm = measure_holonomy(model_lm, theta_lm, b1_l, b2_l, b3_l, x_probe_l, 1.5e-3, LM_WD, is_lm=True)
    assert hol_lm["identical_ctrl"] < 1e-6, f"Transformer LM identical_ctrl failed in smoke: {hol_lm['identical_ctrl']:.2e}"

    c_opts = {}
    for opt_kind, lr_opt in (("SGD", 0.1), ("SGDM", 0.05), ("AdamW", 1.0e-3)):
        c_val = measure_stateful_opt_holonomy(model_lm, theta_lm, opt_kind, m_buf, v_buf, 2, b1_l, b2_l, lr_opt, LM_WD)
        assert math.isfinite(c_val), f"Non-finite stateful holonomy for {opt_kind}"
        c_opts[opt_kind] = c_val

    with tempfile.TemporaryDirectory(prefix="exp133_smoke_") as tmpdir:
        smoke_metrics = [
            {"part": "A1_bcrit_scaling", "arch": "ResNet34_GN", "k_mult": 1, "scaling_rule": "base_k1", "test_acc": ev_gn["test_acc"], **hol_gn},
            {"part": "B1_lm_warmup", "arm": "Warmup_Cosine", "early_C_param_norm": c_opts["AdamW"], **hol_lm},
            {"part": "B1_lm_warmup", "arm": "NoWarmup_Cosine", "early_C_param_norm": c_opts["AdamW"], **hol_lm},
            {"part": "B2_lm_opt_holonomy", "arm": "SGD", "C_opt_param_norm": c_opts["SGD"], **hol_lm},
            {"part": "B2_lm_opt_holonomy", "arm": "SGDM", "C_opt_param_norm": c_opts["SGDM"], **hol_lm},
            {"part": "B2_lm_opt_holonomy", "arm": "AdamW", "C_opt_param_norm": c_opts["AdamW"], **hol_lm},
        ]
        m_path = os.path.join(tmpdir, "metrics_smoke.jsonl")
        t_path = os.path.join(tmpdir, "traj_smoke.npz")
        p_path = os.path.join(tmpdir, "summary_smoke.png")
        with open(m_path, "w") as f:
            for r in smoke_metrics:
                f.write(json.dumps(r) + "\n")
        np.savez_compressed(t_path, vis=ev_gn["tr_loss_f16"], lm=ev_lm["tr_loss_f16"])
        plot_summary(smoke_metrics, p_path)
        for p in (m_path, t_path, p_path):
            assert os.path.isfile(p) and os.path.getsize(p) > 0, f"Smoke artifact missing or empty: {p}"

    print(
        f"[PRE-FLIGHT SMOKE PASS] {EXP_ID} in {time.time() - t0:.2f}s | "
        f"vis(C={c_in},H={h_img},W={w_img},w={base_w},cls={num_cls},n_tr={n_tr},n_te={n_te},bs={b_vis},b_pr={b_probe_vis}) "
        f"lm(L={lm_layers_sm},h={lm_heads_sm},hd={lm_head_dim_sm},d={lm_d_model_sm},bs={lm_batch_sm},T={lm_seq_sm},V={lm_vocab_sm}) | "
        f"gn_ctrl={hol_gn['identical_ctrl']:.2e} lm_ctrl={hol_lm['identical_ctrl']:.2e} (<1e-6)"
    )


def run_exp112() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    print(f"Starting {EXP_ID} (Stage3-Mainstream) | DEVICE={DEVICE}")
    all_metrics, all_curves, completed_keys = load_checkpoints()
    traj_store = {}

    run_part_a(all_metrics, all_curves, traj_store, completed_keys)
    run_part_b(all_metrics, all_curves, traj_store, completed_keys)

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
    if not traj_store:
        traj_store["meta_count"] = np.array([len(all_metrics)], dtype=np.int64)
    np.savez_compressed(traj_path, **traj_store)
    plot_summary(all_metrics, plot_path)

    print_kill_criteria(all_metrics)
    print(f"\nCompleted {EXP_ID} in {time.time() - t0:.1f}s. Saved {len(all_metrics)} metric rows, {len(all_curves)} curve rows.")


def main() -> None:
    run_smoke()
    run_exp112()


if __name__ == "__main__":
    main()
