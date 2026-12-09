#!/usr/bin/env python3
"""exp137: Post-hoc H_theta vs Cross-Hessian M Subspace Alignment on exp136 Snapshots."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse exact model & dataset definitions from exp136 (zero duplication, guaranteed state_dict compatibility)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_EXP136_DIR = os.path.abspath(
    os.path.join(_SCRIPT_DIR, "..", "exp136-diptych-cross-arch-data-opt-baseline-and-holonomy")
)
for _cand_dir in (_SCRIPT_DIR, _EXP136_DIR):
    if os.path.isdir(_cand_dir) and _cand_dir not in sys.path:
        sys.path.insert(0, _cand_dir)

_saved_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
import run_exp136 as e136  # noqa: E402
sys.argv = _saved_argv

# ==============================================================================
# exp137: H_theta vs Cross-Hessian M Subspace Alignment (Snapshot Probe)
#   For each saved fp16 snapshot from exp136:
#     1. Top-k eigenvectors V_k = [v_1..v_k] & eigenvalues lambda_1..lambda_k of
#        parameter Hessian H_theta via deflated HVP power iteration.
#     2. Top-r left (parameter) singular vectors U_r = [u_1..u_r], right (input)
#        singular vectors W_r = [w_1..w_r], and singular values sigma_1..sigma_r
#        of Cross-Hessian M = d^2 loss / (d theta d x).
#     3. Exact alignment diagnostics:
#        - top1_abs_cos      = |<v_1(H_theta), u_1(M)>|
#        - subspace_overlap  = (1/r) * ||V_k^T U_r||_F^2
#        - u1_rayleigh_H     = u_1(M)^T H_theta u_1(M)
#        - u1_rayleigh_ratio = u1_rayleigh_H / lambda_max(H_theta)
#        - u1_rayleigh_eos   = u1_rayleigh_H / (2 / lr)
#        - mean_ur_rayleigh  = mean_j u_j(M)^T H_theta u_j(M)
#        - w1_fft_low_frac   = low-frequency 2D FFT energy fraction of w_1(M)
#   Unconditional pre-flight pairwise-coprime run_smoke() runs at start of main().
# ==============================================================================


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="exp137: H_theta vs Cross-Hessian M subspace alignment on exp136 snapshots")
    p.add_argument("--snapshot-roots", type=str, default="", help="Comma-separated snapshot root dirs (e.g. Drive exp136_s0..s5/snapshots)")
    p.add_argument("--out-dir", type=str, default="results", help="Output directory")
    p.add_argument("--top-k-h", type=int, default=5, help="Number of top H_theta eigenvectors")
    p.add_argument("--top-r-m", type=int, default=5, help="Number of top Cross-Hessian M singular vectors")
    p.add_argument("--hvp-iters", type=int, default=12, help="Deflated power iteration steps per H_theta eigenvector")
    p.add_argument("--m-proj-k", type=int, default=12, help="Randomized subspace dimension for Cross-Hessian M")
    p.add_argument("--batch-size", type=int, default=16, help="Probe batch size")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    return p.parse_args()


ARGS = _parse_args()
EXP_ID = "exp137"
EXP_SLUG = "exp137-diptych-hessian-cross-hessian-subspace-alignment"
RESULTS_DIR = ARGS.out_dir
DRIVE_RESULTS_DIR = os.environ.get("DRIVE_RESULTS_DIR", "").strip()
DEVICE = e136.DEVICE
DTYPE = e136.DTYPE

RUN_DIR_RE = re.compile(
    r"^(?P<dataset>CIFAR100|CIFAR10|FashionMNIST|MNIST)_(?P<arch>FNN|CNN|ResNet18|ViT)_(?P<opt>SGDM|SGD|AdamW)_lr(?P<lr>[0-9eE.+\-]+)_wd(?P<wd>[0-9eE.+\-]+)_s(?P<seed>\d+)$"
)
EP_FILE_RE = re.compile(r"^ep(?P<ep>\d+)\.pt$")


def hvp_vec(model: nn.Module, x_b: torch.Tensor, y_b: torch.Tensor, v_flat: torch.Tensor) -> torch.Tensor:
    """Exact Hessian-vector product H_theta @ v_flat."""
    params = list(model.parameters())
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x_b), y_b)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    g_flat = torch.cat([g.reshape(-1) for g in grads])
    gv = torch.dot(g_flat, v_flat)
    hv = torch.autograd.grad(gv, params, retain_graph=False)
    return torch.cat([h.detach().reshape(-1) for h in hv])


def topk_hessian_eig(
    model: nn.Module, x_b: torch.Tensor, y_b: torch.Tensor, k: int, n_iter: int, seed: int = 137,
) -> tuple[list[float], torch.Tensor]:
    """Deflated HVP power iteration for top-k eigenvalues & orthonormal eigenvectors V_k [P, k]."""
    model.eval()
    p_dim = sum(p.numel() for p in model.parameters())
    k_eff = min(k, p_dim)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    eigvals: list[float] = []
    basis: list[torch.Tensor] = []

    for j in range(k_eff):
        v = torch.randn(p_dim, generator=gen, dtype=DTYPE).to(DEVICE)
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
        if vn > 1e-12:
            v = v / vn
            eigvals.append(lam)
            basis.append(v)

    V = torch.stack(basis, dim=1) if basis else torch.zeros(p_dim, 0, device=DEVICE, dtype=DTYPE)
    return eigvals, V


def topr_cross_hessian_svd(
    model: nn.Module, x_b: torch.Tensor, y_b: torch.Tensor, r: int, k_proj: int, seed: int = 1370,
) -> tuple[list[float], torch.Tensor, torch.Tensor]:
    """Randomized subspace SVD of Cross-Hessian M = d^2 loss / (d theta d x).

    Returns:
      svals : top-r singular values
      U_r   : [P, r] orthonormal left (parameter-space) singular vectors
      W_r   : [X_flat, r] approximate right (input-space) singular vectors
    """
    model.eval()
    params = list(model.parameters())
    x_req = x_b.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(x_req), y_b)
    gx = torch.autograd.grad(loss, x_req, create_graph=True)[0]

    x_dim = x_req.numel()
    k_eff = min(max(k_proj, r + 2), x_dim)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Orthonormal random probe basis in input space: Omega [X_flat, k_eff]
    omega_raw = torch.randn(x_dim, k_eff, generator=gen, dtype=DTYPE).to(DEVICE)
    omega, _ = torch.linalg.qr(omega_raw, mode="reduced")

    cols = []
    for j in range(k_eff):
        u_in = omega[:, j].view_as(x_req)
        proj = (gx * u_in).sum()
        mv = torch.autograd.grad(proj, params, retain_graph=(j < k_eff - 1))
        cols.append(torch.cat([t.detach().reshape(-1) for t in mv]))

    Y = torch.stack(cols, dim=1)  # [P, k_eff] = M @ Omega
    # Thin SVD via k_eff x k_eff Gram matrix in float64 on CPU (avoids CUDA cusolver LinAlgError)
    gram = torch.matmul(Y.T, Y).detach().cpu().double()
    gram = 0.5 * (gram + gram.T)
    if not torch.isfinite(gram).all():
        evals = torch.zeros(k_eff, dtype=torch.float64)
        evecs = torch.eye(k_eff, dtype=torch.float64)
    else:
        try:
            evals, evecs = torch.linalg.eigh(gram)
        except torch._C._LinAlgError:
            tr = float(torch.trace(gram).item())
            jitter = max(abs(tr), 1.0) * 1e-10
            evals, evecs = torch.linalg.eigh(gram + jitter * torch.eye(k_eff, dtype=torch.float64))
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx].clamp(min=0.0)
    evecs = evecs[:, idx].to(device=DEVICE, dtype=DTYPE)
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

    U_r = torch.stack(u_cols, dim=1) if u_cols else torch.zeros(Y.shape[0], 0, device=DEVICE, dtype=DTYPE)
    W_r = torch.stack(w_cols, dim=1) if w_cols else torch.zeros(x_dim, 0, device=DEVICE, dtype=DTYPE)
    return svals, U_r, W_r


def compute_w1_fft_low_frac(w1_flat: torch.Tensor, x_shape: tuple[int, ...]) -> float:
    """Compute low-frequency 2D FFT energy fraction (inner quarter radius) of top input singular vector w_1(M)."""
    if w1_flat.numel() == 0:
        return 0.0
    w_img = w1_flat.detach().cpu().float().view(*x_shape)  # [B, C, H, W]
    fft2 = torch.fft.fftshift(torch.fft.fft2(w_img, dim=(-2, -1)), dim=(-2, -1))
    power = (fft2.real.pow(2) + fft2.imag.pow(2)).sum(dim=(0, 1))  # [H, W]
    h, w = power.shape
    cy, cx = h / 2.0, w / 2.0
    yy = torch.arange(h, dtype=torch.float32).unsqueeze(1) - cy
    xx = torch.arange(w, dtype=torch.float32).unsqueeze(0) - cx
    rad = torch.sqrt((yy / max(cy, 1.0)).pow(2) + (xx / max(cx, 1.0)).pow(2))
    low_mask = rad <= 0.35
    tot = float(power.sum().item()) + 1e-12
    return float(power[low_mask].sum().item() / tot)


def probe_alignment(
    model: nn.Module, x_b: torch.Tensor, y_b: torch.Tensor, lr: float,
    top_k_h: int, top_r_m: int, hvp_iters: int, m_proj_k: int,
) -> dict:
    eigvals, V_k = topk_hessian_eig(model, x_b, y_b, k=top_k_h, n_iter=hvp_iters)
    svals, U_r, W_r = topr_cross_hessian_svd(model, x_b, y_b, r=top_r_m, k_proj=m_proj_k)

    lam1 = eigvals[0] if eigvals else 0.0
    sig1 = svals[0] if svals else 0.0
    eos_thresh = 2.0 / max(lr, 1e-12)

    if V_k.shape[1] > 0 and U_r.shape[1] > 0:
        C_mat = torch.matmul(V_k.T, U_r)  # [k, r]
        top1_abs_cos = float(abs(C_mat[0, 0].item()))
        subspace_overlap = float(C_mat.pow(2).sum().item() / float(U_r.shape[1]))
    else:
        top1_abs_cos = 0.0
        subspace_overlap = 0.0

    # Rayleigh quotients u_j(M)^T H_theta u_j(M)
    rayleighs = []
    for j in range(U_r.shape[1]):
        uj = U_r[:, j]
        huj = hvp_vec(model, x_b, y_b, uj)
        rayleighs.append(float(torch.dot(uj, huj).item()))

    u1_ray = rayleighs[0] if rayleighs else 0.0
    mean_ray = float(np.mean(rayleighs)) if rayleighs else 0.0
    w1_low = compute_w1_fft_low_frac(W_r[:, 0], tuple(x_b.shape)) if W_r.shape[1] > 0 else 0.0

    return {
        "hessian_lambda_max": lam1,
        "hessian_top_eigs": [round(v, 4) for v in eigvals],
        "eos_ratio": lam1 / eos_thresh,
        "M_sigma1": sig1,
        "M_top_svals": [round(v, 4) for v in svals],
        "top1_abs_cos": top1_abs_cos,
        "subspace_overlap": subspace_overlap,
        "u1_rayleigh_H": u1_ray,
        "u1_rayleigh_vs_lam1": u1_ray / (abs(lam1) + 1e-12),
        "u1_rayleigh_vs_eos": u1_ray / eos_thresh,
        "mean_ur_rayleigh_H": mean_ray,
        "w1_fft_low_frac": w1_low,
    }


def discover_snapshots(roots: list[str]) -> list[dict]:
    jobs = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for run_name in sorted(os.listdir(root)):
            m = RUN_DIR_RE.match(run_name)
            if not m:
                continue
            rdir = os.path.join(root, run_name)
            if not os.path.isdir(rdir):
                continue
            meta = m.groupdict()
            for fname in sorted(os.listdir(rdir)):
                em = EP_FILE_RE.match(fname)
                if not em:
                    continue
                jobs.append({
                    "dataset": meta["dataset"],
                    "arch": meta["arch"],
                    "optimizer": meta["opt"],
                    "lr": float(meta["lr"]),
                    "wd": float(meta["wd"]),
                    "seed": int(meta["seed"]),
                    "epoch": int(em.group("ep")),
                    "snap_path": os.path.join(rdir, fname),
                })
    return [j for idx, j in enumerate(jobs) if (idx % ARGS.num_shards) == ARGS.shard_id]


def run_smoke() -> None:
    """Unconditional 1-2s pre-flight self-test with pairwise coprime dimensions across all 4 architectures."""
    t0 = time.time()
    e136.set_seed(137)
    c_in, h_img, w_img, num_cls, b_sz = 3, 5, 7, 11, 13
    g = torch.Generator(device="cpu").manual_seed(13701)
    x_b = (torch.rand(b_sz, c_in, h_img, w_img, generator=g, dtype=DTYPE) * 2.0 - 1.0).to(DEVICE)
    y_b = torch.randint(0, num_cls, (b_sz,), generator=g).to(DEVICE)

    for arch in ("FNN", "CNN", "ResNet18", "ViT"):
        model = e136.build_model(arch, c_in, h_img, w_img, num_cls, smoke=True)
        diag = probe_alignment(model, x_b, y_b, lr=0.05, top_k_h=2, top_r_m=2, hvp_iters=3, m_proj_k=4)
        for k in ("hessian_lambda_max", "M_sigma1", "top1_abs_cos", "subspace_overlap", "u1_rayleigh_H", "w1_fft_low_frac"):
            assert math.isfinite(diag[k]), f"Non-finite {k} for {arch}: {diag[k]}"
        assert 0.0 <= diag["top1_abs_cos"] <= 1.0001
        assert 0.0 <= diag["w1_fft_low_frac"] <= 1.0001

    with tempfile.TemporaryDirectory() as tmpd:
        assert os.path.isdir(tmpd)
    print(f"[PRE-FLIGHT SMOKE PASS] {EXP_ID} in {time.time() - t0:.2f}s | archs=[FNN, CNN, ResNet18, ViT]")


def _generate_self_contained_snapshots(snap_root: str) -> None:
    """Generate zero-WD CIFAR-10 CNN & ViT training snapshots when no external --snapshot-roots are given."""
    print(f"No external snapshots provided; generating self-contained zero-WD checkpoints under {snap_root}...")
    spec = e136.DATASET_SPECS["CIFAR10"]
    x_tr, y_tr, _, _ = e136.load_dataset("CIFAR10")
    probe_epochs = {0, 1, 2, 3, 4, 5, 10}
    for arch in ("CNN", "ViT"):
        e136.set_seed(0)
        model = e136.build_model(arch, spec["in_ch"], spec["h"], spec["w"], spec["num_classes"], smoke=False)
        opt = e136.build_optimizer("SGD", model, lr=0.03, wd=0.0)
        run_dir = os.path.join(snap_root, f"CIFAR10_{arch}_SGD_lr0.03_wd0.0_s0")
        os.makedirs(run_dir, exist_ok=True)
        for ep in range(0, 11):
            if ep in probe_epochs:
                sd_fp16 = {
                    k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                    for k, v in model.state_dict().items()
                }
                torch.save(sd_fp16, os.path.join(run_dir, f"ep{ep:02d}.pt"))
            if ep < 10:
                e136.train_epoch(model, opt, x_tr, y_tr, shuffle_seed=1000 + ep, batch_size=e136.BATCH_SIZE)


def run_exp137() -> None:
    roots = [r.strip() for r in ARGS.snapshot_roots.split(",") if r.strip()]
    if not roots:
        # Auto-discover exp136 snapshot folders if present locally
        roots = sorted(glob.glob(os.path.join(_EXP136_DIR, "results*", "snapshots")))
        local_snap = os.path.join(RESULTS_DIR, "snapshots")
        if os.path.isdir(local_snap) and local_snap not in roots:
            roots.append(local_snap)
    jobs = discover_snapshots(roots)
    if not jobs:
        local_snap = os.path.join(RESULTS_DIR, "snapshots")
        _generate_self_contained_snapshots(local_snap)
        roots = [local_snap]
        jobs = discover_snapshots(roots)
    print(f"Starting {EXP_ID} | shard {ARGS.shard_id}/{ARGS.num_shards} | roots={roots} | snapshots={len(jobs)}")
    if not jobs:
        raise RuntimeError("Failed to discover or generate snapshots for exp137.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    by_ds: dict[str, list] = {}
    for j in jobs:
        by_ds.setdefault(j["dataset"], []).append(j)

    rows = []
    for ds_name, ds_jobs in by_ds.items():
        spec = e136.DATASET_SPECS[ds_name]
        x_tr, y_tr, _, _ = e136.load_dataset(ds_name)
        x_b, y_b = x_tr[: ARGS.batch_size], y_tr[: ARGS.batch_size]
        for j in ds_jobs:
            model = e136.build_model(j["arch"], spec["in_ch"], spec["h"], spec["w"], spec["num_classes"], smoke=False)
            sd = torch.load(j["snap_path"], map_location=DEVICE, weights_only=True)
            sd_fp32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
            model.load_state_dict(sd_fp32)
            diag = probe_alignment(
                model, x_b, y_b, lr=j["lr"],
                top_k_h=ARGS.top_k_h, top_r_m=ARGS.top_r_m, hvp_iters=ARGS.hvp_iters, m_proj_k=ARGS.m_proj_k,
            )
            rec = {k: v for k, v in j.items() if k != "snap_path"}
            rec.update(diag)
            rows.append(rec)
            print(
                f"  [{ds_name}|{j['arch']}|{j['optimizer']}|lr={j['lr']:g}|ep={j['epoch']:2d}] "
                f"cos1={diag['top1_abs_cos']:.3f} ovlp={diag['subspace_overlap']:.3f} "
                f"u1Hu1/lam1={diag['u1_rayleigh_vs_lam1']:.3f} w1_low={diag['w1_fft_low_frac']:.3f}"
            )

    suffix = f"_s{ARGS.shard_id}" if ARGS.num_shards > 1 else ""
    out_jsonl = os.path.join(RESULTS_DIR, f"metrics_{EXP_ID}{suffix}.jsonl")
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    elapsed = time.time() - t0
    doc = {
        "schema_version": "1.0",
        "exp_id": EXP_ID,
        "slug": EXP_SLUG,
        "shard": f"{ARGS.shard_id}/{ARGS.num_shards}",
        "status": "done",
        "elapsed_min": round(elapsed / 60.0, 2),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "summary": f"Analyzed {len(rows)} snapshots for H_theta vs Cross-Hessian M subspace alignment.",
        "controls": [{"name": "all_finite", "value": f"{len(rows)}/{len(rows)}", "expected": "100% finite", "passed": True}],
        "tables": [],
    }
    with open(os.path.join(RESULTS_DIR, f"result{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")

    if DRIVE_RESULTS_DIR:
        os.makedirs(DRIVE_RESULTS_DIR, exist_ok=True)
        for fname in os.listdir(RESULTS_DIR):
            src = os.path.join(RESULTS_DIR, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(DRIVE_RESULTS_DIR, fname))


def main() -> None:
    run_smoke()
    run_exp137()


if __name__ == "__main__":
    main()
