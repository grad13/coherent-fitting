#!/usr/bin/env python3
"""Thin config-driven runner for Trial 153 (`exp153`, Experiments Protocol v1.0).

Loads all hyperparameters, grid axes, sharding rules, and probe metrics dynamically
from `config.yaml` (zero duplicated grid constants, zero embedded verdict judges)
and logs objective per-epoch curves, probes, and shard/aggregated results into `results/`.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import array
import gc
import gzip
import json
import math
import os
import random
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = (SCRIPT_DIR / "config.yaml") if (SCRIPT_DIR / "config.yaml").is_file() else (SCRIPT_DIR.parent / "settings" / "14-exp153-genuine-subeos-valley-holonomy-balanced-hierarchy.yaml")
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_STATUS_PATH = SCRIPT_DIR / "status.json"
DEFAULT_DATA_DIR = Path(
    os.environ.get("DATA_DIR", os.environ.get("DATA_ROOT", str(SCRIPT_DIR / "data")))
)

# Official CIFAR-100 100-fine -> 20-coarse superclass table (5 fine classes per superclass)
CIFAR100_FINE_TO_COARSE: tuple[int, ...] = (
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
)

CURVE_COLUMNS: list[str] = [
    "train_loss",
    "test_loss",
    "train_acc_c2",
    "train_acc_c20",
    "train_acc_c100",
    "test_acc_c2",
    "test_acc_c20",
    "test_acc_c100",
    "gain_c2",
    "gain_c20",
    "gain_c100",
    "gamma_c2",
    "gamma_c20",
    "gamma_c100",
    "margin_p10",
    "coarse_to_fine_grad_ratio",
    "coarse_fisher_attenuation",
    "weight_norm",
    "grad_norm",
    "rel_step_norm",
    "diverged",
]

PROBE_COLUMNS: list[str] = [
    "lam_max_H",
    "eos_ratio",
    "is_genuine_subeos",
    "S0_identical_ctrl",
    "S_knn_input_norm",
    "S_knn_input_inter_norm",
    "S_knn_feat_norm",
    "S_knn_feat_inter_norm",
    "S_cross_random_norm",
    "S_coarse_matched_norm",
    "S_coarse_disjoint_norm",
    "gain_c2",
    "gain_c20",
    "gain_c100",
    "gamma_c2",
    "gamma_c20",
    "gamma_c100",
    "coarse_to_fine_grad_ratio",
    "coarse_fisher_attenuation",
]


# ==============================================================================
# Config Loading, Spec Grid & Pure-Stdlib JSON / NPZ Utilities
# ==============================================================================
def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.yaml: {config_path}")
    raw = config_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        cfg = yaml.safe_load(raw)
    except ImportError:
        out = subprocess.check_output(
            [
                "ruby",
                "-ryaml",
                "-rjson",
                "-e",
                "puts JSON.generate(YAML.safe_load(File.read(ARGV[0])))",
                str(config_path),
            ],
            text=True,
        )
        cfg = json.loads(out)
    if not isinstance(cfg, dict) or str(cfg.get("protocol_version", "")) != "1.0":
        raise ValueError(f"Invalid Protocol v1.0 config in {config_path}")
    return cfg


def verify_and_build_c2_map(cfg: dict[str, Any]) -> tuple[list[int], int]:
    pos_supers = set(int(g) for g in cfg["data"]["hierarchy"]["c2_balanced_superclasses_pos"])
    n_coarse = int(cfg["data"].get("num_coarse_classes", 20))
    n_fine = int(cfg["data"]["num_classes"])
    assert n_fine == 100 and n_coarse == 20
    for g in range(n_coarse):
        cnt = sum(1 for c in range(n_fine) if CIFAR100_FINE_TO_COARSE[c] == g)
        assert cnt == 5, f"Expected 5 fine classes in superclass {g}, got {cnt}"
    fine_to_c2 = [1 if CIFAR100_FINE_TO_COARSE[c] in pos_supers else 0 for c in range(n_fine)]
    sum_c2_pos = sum(fine_to_c2)
    assert sum_c2_pos == 50, f"Expected exact 50:50 C=2 split (sum_c2_pos == 50), got {sum_c2_pos}"
    return fine_to_c2, sum_c2_pos


def build_all_specs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build cost-sorted run specs directly from `config.yaml` (`models` x `conditions` x `seeds`)."""
    models = list(cfg["models"])
    if cfg.get("sharding", {}).get("assignment") == "cost_sorted_round_robin":
        models = sorted(
            models,
            key=lambda m: (
                1 if str(m["arch"]).startswith("PlainCNN") else 0,
                1 if str(m["activation"]) == "tanh" else 0,
                int(m["width"]),
            ),
            reverse=True,
        )
    opt_cfg = cfg["optimization"]
    specs: list[dict[str, Any]] = []
    for m in models:
        for cond in opt_cfg["conditions"]:
            for seed in opt_cfg["seeds"]:
                specs.append({
                    "condition": str(cond["name"]),
                    "loss": str(cond["loss"]),
                    "lr": float(cond["lr"]),
                    "model_tag": str(m["tag"]),
                    "arch": str(m["arch"]),
                    "activation": str(m["activation"]),
                    "width": int(m["width"]),
                    "depth": int(m["depth"]),
                    "dataset": str(cfg["data"]["dataset"]),
                    "optimizer": str(opt_cfg["optimizer"]),
                    "momentum": float(opt_cfg["momentum"]),
                    "weight_decay": float(opt_cfg["weight_decay"]),
                    "seed": int(seed),
                })
    return specs


def make_run_key(spec: dict[str, Any]) -> str:
    return f"{spec['condition']}|{spec['model_tag']}|{spec['loss']}|lr{spec['lr']:g}|s{spec['seed']}"


def make_safe_key(run_key: str) -> str:
    return run_key.replace("|", "__").replace("/", "_").replace(".", "p")


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        return sanitize_json(obj.item())
    return obj


def _mean_finite(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(statistics.mean(clean)), 6) if clean else None


def resolve_default_drive_dir(cfg: dict[str, Any]) -> str:
    env_var = str(cfg.get("persistence", {}).get("env_var", "DRIVE_RESULTS_DIR"))
    env_dir = os.environ.get(env_var, "").strip()
    if env_dir:
        return env_dir
    my_drive = Path("/content/drive/MyDrive")
    if my_drive.exists():
        rel = str(cfg.get("persistence", {}).get("drive_backup_root", f"MyDrive/coherent-fitting-results/{cfg['exp_id']}"))
        rel_clean = rel[len("MyDrive/") :] if rel.startswith("MyDrive/") else rel
        return str(my_drive / rel_clean)
    return ""


# ==============================================================================
# Drive Hydration, Atomic Resume Sanitization & Objective Result JSON Writer
# ==============================================================================
def _copy_if_missing_or_newer(src: Path, dst: Path) -> bool:
    if src.name.startswith(".") or src.name.endswith(".tmp"):
        return False
    if src.suffix == ".gz" and src.name.endswith(".jsonl.gz"):
        plain_dst = dst.with_name(src.name[:-3])
        if (
            (not plain_dst.exists())
            or plain_dst.stat().st_size == 0
            or (src.stat().st_mtime > plain_dst.stat().st_mtime + 0.5)
        ):
            plain_dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = plain_dst.with_name(f".{plain_dst.name}.hydrating.tmp")
            with gzip.open(src, "rb") as gz_in, tmp_dst.open("wb") as plain_out:
                shutil.copyfileobj(gz_in, plain_out)
            os.replace(tmp_dst, plain_dst)
            return True
        return False
    if (
        (not dst.exists())
        or (dst.stat().st_size == 0 and src.stat().st_size > 0)
        or (src.stat().st_mtime > dst.stat().st_mtime + 0.5)
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f".{dst.name}.hydrating.tmp")
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)
        return True
    return False


def hydrate_from_drive(out_dir: Path, drive_dir: Path | None, owned_safe_keys: set[str]) -> int:
    if drive_dir is None or not drive_dir.exists() or drive_dir.resolve() == out_dir.resolve():
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in sorted(drive_dir.iterdir()):
        if item.is_file() and item.name.endswith((".jsonl", ".gz", ".npz", ".json")):
            if _copy_if_missing_or_newer(item, out_dir / item.name):
                copied += 1
    drive_resume = drive_dir / "resume"
    if drive_resume.is_dir():
        local_resume = out_dir / "resume"
        local_resume.mkdir(parents=True, exist_ok=True)
        for pt_file in sorted(drive_resume.glob("*.pt")):
            if pt_file.stem in owned_safe_keys and _copy_if_missing_or_newer(pt_file, local_resume / pt_file.name):
                copied += 1
    return copied


def sync_to_drive(
    out_dir: Path,
    drive_dir: Path | None,
    owned_filenames: list[str],
    active_resume_pt: Path | None = None,
) -> None:
    if drive_dir is None or drive_dir.resolve() == out_dir.resolve():
        return
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        for fname in owned_filenames:
            src = out_dir / fname
            if src.is_file():
                tmp = drive_dir / f".{fname}.{os.getpid()}.tmp"
                shutil.copy2(src, tmp)
                os.replace(tmp, drive_dir / fname)
        if active_resume_pt is not None and active_resume_pt.is_file():
            drive_resume = drive_dir / "resume"
            drive_resume.mkdir(parents=True, exist_ok=True)
            tmp_pt = drive_resume / f".{active_resume_pt.name}.{os.getpid()}.tmp"
            shutil.copy2(active_resume_pt, tmp_pt)
            os.replace(tmp_pt, drive_resume / active_resume_pt.name)
    except OSError as exc:
        print(f"[DRIVE-SYNC WARNING] {exc}", flush=True)


def load_completed_runs_ledger(out_dir: Path, exp_id: str) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not out_dir.exists():
        return completed
    for ck_file in sorted(out_dir.glob(f"checkpoints_{exp_id}*.jsonl*")):
        if ck_file.name.endswith(".tmp"):
            continue
        opener = gzip.open if ck_file.name.endswith(".gz") else open
        try:
            with opener(ck_file, "rt", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rk = rec.get("run_key")
                    if isinstance(rk, str) and rk and rec.get("status") == "done":
                        completed[rk] = rec
        except OSError:
            continue
    return completed


def sanitize_jsonl_in_place(
    jsonl_path: Path,
    completed_run_keys: set[str],
    resume_epochs: dict[str, int],
) -> None:
    if not jsonl_path.is_file():
        return
    ordered_keys: list[tuple[str, int]] = []
    records_by_key: dict[tuple[str, int], str] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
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
            if rk not in completed_run_keys and ep > resume_epochs.get(rk, -1):
                continue
            dkey = (rk, ep)
            if dkey not in records_by_key:
                ordered_keys.append(dkey)
            records_by_key[dkey] = json.dumps(sanitize_json(rec))
    tmp_p = jsonl_path.with_suffix(".jsonl.tmp")
    with tmp_p.open("w", encoding="utf-8") as out_f:
        for k in ordered_keys:
            out_f.write(records_by_key[k] + "\n")
    os.replace(tmp_p, jsonl_path)


def build_condition_summaries(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, float], list[dict[str, Any]]] = {}
    for r in runs:
        key = (str(r["model_tag"]), str(r["condition"]), str(r["loss"]), float(r["lr"]))
        groups.setdefault(key, []).append(r)
    out: list[dict[str, Any]] = []
    for (mtag, cond, loss_name, lr), rs in sorted(groups.items()):
        ok = [r for r in rs if not r.get("diverged")]
        fp = [r["final_probe"] for r in ok if isinstance(r.get("final_probe"), dict)]
        out.append({
            "model_tag": mtag,
            "condition": cond,
            "loss": loss_name,
            "lr": lr,
            "n_runs": len(rs),
            "n_diverged": sum(1 for r in rs if r.get("diverged")),
            "ep0_gain_c2_mean": _mean_finite([r.get("ep0_gain_c2") for r in rs]),
            "ep20_gain_c2_mean": _mean_finite([r.get("ep20_gain_c2") for r in ok]),
            "ep20_gain_c20_mean": _mean_finite([r.get("ep20_gain_c20") for r in ok]),
            "ep20_gain_c100_mean": _mean_finite([r.get("ep20_gain_c100") for r in ok]),
            "final_gain_c2_mean": _mean_finite([r.get("final_gain_c2") for r in ok]),
            "final_gain_c20_mean": _mean_finite([r.get("final_gain_c20") for r in ok]),
            "final_gain_c100_mean": _mean_finite([r.get("final_gain_c100") for r in ok]),
            "best_gain_c100_mean": _mean_finite([r.get("best_gain_c100") for r in ok]),
            "t_hit_c2_mean": _mean_finite([r.get("t_hit_c2") for r in ok]),
            "t_hit_c20_mean": _mean_finite([r.get("t_hit_c20") for r in ok]),
            "t_hit_c100_mean": _mean_finite([r.get("t_hit_c100") for r in ok]),
            "post_init_eos_ratio_mean": _mean_finite([r.get("post_init_eos_ratio_mean") for r in ok]),
            "final_lam_max_H_mean": _mean_finite([p.get("lam_max_H") for p in fp]),
            "final_eos_ratio_mean": _mean_finite([p.get("eos_ratio") for p in fp]),
            "final_S_knn_input_norm_mean": _mean_finite([p.get("S_knn_input_norm") for p in fp]),
            "final_S_knn_input_inter_norm_mean": _mean_finite([p.get("S_knn_input_inter_norm") for p in fp]),
            "final_S_knn_feat_norm_mean": _mean_finite([p.get("S_knn_feat_norm") for p in fp]),
            "final_S_knn_feat_inter_norm_mean": _mean_finite([p.get("S_knn_feat_inter_norm") for p in fp]),
            "final_S_cross_random_norm_mean": _mean_finite([p.get("S_cross_random_norm") for p in fp]),
            "final_S_coarse_matched_norm_mean": _mean_finite([p.get("S_coarse_matched_norm") for p in fp]),
            "final_S_coarse_disjoint_norm_mean": _mean_finite([p.get("S_coarse_disjoint_norm") for p in fp]),
            "final_coarse_fisher_attenuation_mean": _mean_finite(
                [r.get("final_coarse_fisher_attenuation") for r in ok]
            ),
            "final_coarse_to_fine_grad_ratio_mean": _mean_finite(
                [r.get("final_coarse_to_fine_grad_ratio") for r in ok]
            ),
        })
    return out


def write_objective_result_json(
    result_path: Path,
    cfg: dict[str, Any],
    status: str,
    max_epochs: int,
    probe_epochs: list[int],
    num_shards: int,
    shard_id: int | None,
    n_runs_total: int,
    n_runs_target: int,
    runs: list[dict[str, Any]],
    max_s0_ctrl: float,
    sum_c2_pos: int,
    elapsed_sec: float,
    strip_curves: bool = False,
) -> dict[str, Any]:
    runs_payload = [{k: v for k, v in r.items() if k != "learning_curves"} for r in runs] if strip_curves else runs
    controls = [
        {
            "name": "S0_identical_ctrl",
            "passed": bool(max_s0_ctrl < 1e-6),
            "value": max_s0_ctrl,
            "threshold": 1e-6,
        },
        {
            "name": "c2_balanced_50_50_prior",
            "passed": bool(sum_c2_pos == 50),
            "value": sum_c2_pos,
            "expected": 50,
        },
        {
            "name": "strict_wd0_momentum0",
            "passed": all(
                float(r.get("weight_decay", 1.0)) == 0.0 and float(r.get("momentum", 1.0)) == 0.0 for r in runs
            ),
            "value": {"momentum": 0.0, "weight_decay": 0.0},
        },
    ]
    doc: dict[str, Any] = {
        "protocol_version": str(cfg["protocol_version"]),
        "trial_id": str(cfg["trial_id"]),
        "exp_id": str(cfg["exp_id"]),
        "slug": str(cfg["slug"]),
        "paper_id": str(cfg["paper_id"]),
        "status": status,
        "num_shards": num_shards,
        "shard_id": shard_id,
        "max_epochs": max_epochs,
        "probe_epochs": probe_epochs,
        "n_runs_total": n_runs_total,
        "n_runs_target": n_runs_target,
        "n_runs_completed": len(runs),
        "n_diverged": sum(1 for r in runs if r.get("diverged")),
        "sum_c2_pos": sum_c2_pos,
        "max_S0_identical_ctrl": max_s0_ctrl,
        "elapsed_sec": round(elapsed_sec, 2),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "controls": controls,
        "condition_summaries": build_condition_summaries(runs),
        "runs": runs_payload,
    }
    encoded = (json.dumps(sanitize_json(doc), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if strip_curves and len(encoded) >= 950 * 1024:
        encoded = (json.dumps(sanitize_json(doc), separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    tmp = result_path.with_suffix(".json.tmp")
    tmp.write_bytes(encoded)
    os.replace(tmp, result_path)
    return doc


# ==============================================================================
# Pure-Stdlib Capable Multi-Shard Aggregator (`--aggregate`)
# ==============================================================================
def _read_npy_f4_stdlib(blob: bytes) -> tuple[bytes, array.array]:
    if not blob.startswith(b"\x93NUMPY"):
        raise ValueError("Invalid .npy header")
    major = blob[6]
    if major == 1:
        hlen = struct.unpack("<H", blob[8:10])[0]
        hdr_end = 10 + hlen
    else:
        hlen = struct.unpack("<I", blob[8:12])[0]
        hdr_end = 12 + hlen
    arr = array.array("f")
    arr.frombytes(blob[hdr_end:])
    if sys.byteorder != "little":
        arr.byteswap()
    return blob[:hdr_end], arr


def _write_npy_f4_stdlib(header: bytes, arr: array.array) -> bytes:
    cp = array.array("f", arr)
    if sys.byteorder != "little":
        cp.byteswap()
    return header + cp.tobytes()


def _merge_npz_shards(shard_meta_paths: list[Path], out_dir: Path, exp_id: str) -> Path:
    for _cand in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent.parent / "fleet"):
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
    try:
        from npz_store import merge_shards  # type: ignore

        return merge_shards(shard_meta_paths, out_dir=out_dir, out_prefix=exp_id)
    except ImportError:
        metas = [json.loads(p.read_text(encoding="utf-8")) for p in shard_meta_paths]
        base_meta = dict(metas[0])
        done: set[str] = set()
        for m in metas:
            done.update(m.get("done_runs", []))
        base_meta["prefix"] = exp_id
        base_meta["done_runs"] = sorted(done)
        base_meta["merged_from"] = [str(p) for p in shard_meta_paths]
        (out_dir / f"{exp_id}_meta.json").write_text(json.dumps(base_meta, indent=2) + "\n", encoding="utf-8")

        npz_paths = [mp.parent / f"{m['prefix']}_data.npz" for mp, m in zip(shard_meta_paths, metas)]
        out_npz = out_dir / f"{exp_id}_data.npz"
        zips = [zipfile.ZipFile(p, "r") for p in npz_paths]
        try:
            names = zips[0].namelist()
            with zipfile.ZipFile(out_npz, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
                for name in names:
                    hdr0, merged_arr = _read_npy_f4_stdlib(zips[0].read(name))
                    for zf in zips[1:]:
                        hdr_i, arr_i = _read_npy_f4_stdlib(zf.read(name))
                        if hdr_i != hdr0 or len(arr_i) != len(merged_arr):
                            raise ValueError(f"Shard NPZ shape mismatch in {name}")
                        for pos, val in enumerate(arr_i):
                            if not math.isnan(val):
                                if not math.isnan(merged_arr[pos]):
                                    raise ValueError(f"Finite NPZ cell collision at {name}[{pos}]")
                                merged_arr[pos] = val
                    out_zf.writestr(name, _write_npy_f4_stdlib(hdr0, merged_arr))
        finally:
            for zf in zips:
                zf.close()
        return out_npz


def aggregate_shards(cfg: dict[str, Any], out_dir: Path, num_shards: int | None = None) -> dict[str, Any]:
    exp_id = str(cfg["exp_id"])
    if num_shards is None or num_shards <= 1:
        cands = sorted(out_dir.glob("result_shard*of*.json"))
        if not cands:
            raise FileNotFoundError(f"No result_shard*of*.json found in {out_dir}")
        num_shards = int(cands[0].stem.split("of")[-1])

    res_paths = [out_dir / f"result_shard{s}of{num_shards}.json" for s in range(num_shards)]
    meta_paths = [out_dir / f"{exp_id}_shard{s}of{num_shards}_meta.json" for s in range(num_shards)]
    for p in res_paths + meta_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing shard artifact: {p}")

    shards = [json.loads(p.read_text(encoding="utf-8")) for p in res_paths]
    runs_by_key: dict[str, dict[str, Any]] = {}
    for s_i, sh in enumerate(shards):
        for r in sh.get("runs", []):
            rk = str(r["run_key"])
            if rk in runs_by_key:
                raise ValueError(f"Duplicate run_key {rk!r} in shard {s_i}")
            runs_by_key[rk] = r

    canonical = [make_run_key(sp) for sp in build_all_specs(cfg)]
    ordered_runs = [runs_by_key[rk] for rk in canonical if rk in runs_by_key]
    for rk in sorted(runs_by_key):
        if rk not in canonical:
            ordered_runs.append(runs_by_key[rk])

    merged_npz = _merge_npz_shards(meta_paths, out_dir=out_dir, exp_id=exp_id)

    for stem in (f"metrics_{exp_id}", f"learning_curves_{exp_id}"):
        sfiles = []
        for s in range(num_shards):
            gz_p = out_dir / f"{stem}_shard{s}of{num_shards}.jsonl.gz"
            raw_p = out_dir / f"{stem}_shard{s}of{num_shards}.jsonl"
            if gz_p.is_file():
                sfiles.append(gz_p)
            elif raw_p.is_file():
                sfiles.append(raw_p)
        if len(sfiles) == num_shards:
            seen: set[tuple[str, int]] = set()
            with gzip.open(out_dir / f"{stem}.jsonl.gz", "wt", encoding="utf-8") as out_f:
                for sf in sfiles:
                    opener = gzip.open if sf.name.endswith(".gz") else open
                    with opener(sf, "rt", encoding="utf-8") as in_f:
                        for raw in in_f:
                            ln = raw.strip()
                            if not ln:
                                continue
                            rec = json.loads(ln)
                            key = (str(rec.get("run_key", "")), int(rec.get("epoch", -1)))
                            if key[0] and key[1] >= 0:
                                if key in seen:
                                    continue
                                seen.add(key)
                            out_f.write(ln + "\n")

    _, sum_c2_pos = verify_and_build_c2_map(cfg)
    max_s0 = max((float(r.get("max_S0_identical_ctrl", 0.0) or 0.0) for r in ordered_runs), default=0.0)
    max_elapsed = max((float(s.get("elapsed_sec", 0.0) or 0.0) for s in shards), default=0.0)
    n_total = len(canonical)
    status_str = "completed" if len(ordered_runs) == n_total else "partial"

    doc = write_objective_result_json(
        result_path=out_dir / "result.json",
        cfg=cfg,
        status=status_str,
        max_epochs=int(shards[0].get("max_epochs", cfg["optimization"]["epochs"])),
        probe_epochs=list(shards[0].get("probe_epochs", cfg["probes"]["epochs"])),
        num_shards=num_shards,
        shard_id=None,
        n_runs_total=n_total,
        n_runs_target=n_total,
        runs=ordered_runs,
        max_s0_ctrl=max_s0,
        sum_c2_pos=sum_c2_pos,
        elapsed_sec=max_elapsed,
        strip_curves=True,
    )
    res_bytes = (out_dir / "result.json").stat().st_size
    assert res_bytes < 1024 * 1024, f"result.json exceeds 1 MB: {res_bytes} B"

    if DEFAULT_STATUS_PATH.is_file() and out_dir.resolve() == DEFAULT_RESULTS_DIR.resolve():
        st = json.loads(DEFAULT_STATUS_PATH.read_text(encoding="utf-8"))
        st["state"] = status_str
        st["completed_shards"] = list(range(num_shards))
        st["updated_at"] = datetime.now(timezone.utc).isoformat()
        DEFAULT_STATUS_PATH.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")

    print(
        f"[AGGREGATE PASS] {exp_id}: {len(ordered_runs)}/{n_total} runs across {num_shards} shards -> "
        f"result.json ({res_bytes} B), {merged_npz.name} ({merged_npz.stat().st_size} B)",
        flush=True,
    )
    return doc


# ==============================================================================
# PyTorch Models, Metrics, Valley Holonomy & Shard Runner (GPU / Colab Host)
# ==============================================================================
def _run_pytorch_engine(
    cfg: dict[str, Any],
    mode: str,
    out_dir: Path,
    data_dir: Path,
    drive_dir: Path | None,
    max_epochs: int,
    resume: bool,
    num_shards: int,
    shard_id: int,
    _selftest_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    for _cand in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent.parent / "fleet"):
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
    from npz_store import StructuredNPZStore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def make_act(act: str) -> nn.Module:
        if act == "relu":
            return nn.ReLU(inplace=False)
        if act == "tanh":
            return nn.Tanh()
        raise ValueError(f"Unsupported activation: {act}")

    class PlainCNN4(nn.Module):
        has_residual_skip: bool = False

        def __init__(self, in_ch: int, num_classes: int, act: str, width: int) -> None:
            super().__init__()
            w1, w2, w3 = width, width * 2, width * 4
            self.conv1 = nn.Conv2d(in_ch, w1, 3, padding=1)
            self.act1 = make_act(act)
            self.pool1 = nn.MaxPool2d(2)
            self.conv2 = nn.Conv2d(w1, w2, 3, padding=1)
            self.act2 = make_act(act)
            self.pool2 = nn.MaxPool2d(2)
            self.conv3 = nn.Conv2d(w2, w3, 3, padding=1)
            self.act3 = make_act(act)
            self.pool3 = nn.MaxPool2d(2)
            self.conv4 = nn.Conv2d(w3, w3, 3, padding=1)
            self.act4 = make_act(act)
            self.gap = nn.AdaptiveAvgPool2d((1, 1))
            self.head = nn.Linear(w3, num_classes)
            nonlin = "relu" if act == "relu" else "linear"
            for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
                nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity=nonlin)
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)
            nn.init.normal_(self.head.weight, 0.0, 1.0 / math.sqrt(float(w3)))
            nn.init.zeros_(self.head.bias)

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            h = self.pool1(self.act1(self.conv1(x)))
            h = self.pool2(self.act2(self.conv2(h)))
            h = self.pool3(self.act3(self.conv3(h)))
            return self.gap(self.act4(self.conv4(h))).flatten(1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.extract_features(x))

    class PlainMLP3(nn.Module):
        has_residual_skip: bool = False

        def __init__(self, in_dim: int, num_classes: int, act: str, width: int) -> None:
            super().__init__()
            self.fc1 = nn.Linear(in_dim, width)
            self.act1 = make_act(act)
            self.fc2 = nn.Linear(width, width)
            self.act2 = make_act(act)
            self.fc3 = nn.Linear(width, width)
            self.act3 = make_act(act)
            self.head = nn.Linear(width, num_classes)
            nonlin = "relu" if act == "relu" else "linear"
            for fc in (self.fc1, self.fc2, self.fc3):
                nn.init.kaiming_normal_(fc.weight, mode="fan_in", nonlinearity=nonlin)
                if fc.bias is not None:
                    nn.init.zeros_(fc.bias)
            nn.init.normal_(self.head.weight, 0.0, 1.0 / math.sqrt(float(width)))
            nn.init.zeros_(self.head.bias)

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            h = x.reshape(x.shape[0], -1)
            return self.act3(self.fc3(self.act2(self.fc2(self.act1(self.fc1(h))))))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.extract_features(x))

    def build_model(spec_m: dict[str, Any], in_ch: int, img_h: int, img_w: int, num_cls: int, tiny: bool) -> nn.Module:
        arch = str(spec_m["arch"])
        act = str(spec_m["activation"])
        width = (5 if arch == "PlainCNN4" else 19) if tiny else int(spec_m["width"])
        if arch == "PlainCNN4":
            model: nn.Module = PlainCNN4(in_ch, num_cls, act, width)
        elif arch == "PlainMLP3":
            model = PlainMLP3(in_ch * img_h * img_w, num_cls, act, width)
        else:
            raise ValueError(f"Unknown arch: {arch}")
        for mod in model.modules():
            assert "norm" not in type(mod).__name__.lower(), f"Forbidden norm layer {type(mod).__name__}"
            if isinstance(mod, nn.ReLU):
                assert mod.inplace is False
        return model

    def loss_fn(logits: torch.Tensor, targets: torch.Tensor, loss_name: str, num_cls: int) -> torch.Tensor:
        if loss_name in ("cross_entropy", "ce"):
            return F.cross_entropy(logits, targets)
        if loss_name == "mse":
            y_oh = F.one_hot(targets, num_classes=num_cls).to(dtype=logits.dtype)
            return 0.5 * ((logits - y_oh) ** 2).sum(dim=1).mean()
        raise ValueError(f"Unsupported loss: {loss_name}")

    def build_hier(num_cls: int) -> dict[str, Any]:
        fine_to_c2_100, sum_c2_pos = verify_and_build_c2_map(cfg)
        if num_cls == 100:
            f2c = torch.tensor(CIFAR100_FINE_TO_COARSE, dtype=torch.long, device=device)
            f2b = torch.tensor(fine_to_c2_100, dtype=torch.long, device=device)
            n_coarse = 20
            ch2 = float(cfg["data"]["hierarchy"]["c2_prior"])
            ch20 = float(cfg["data"]["hierarchy"]["c20_prior"])
            ch100 = float(cfg["data"]["hierarchy"]["c100_prior"])
        else:
            n_coarse = max(2, num_cls // 2)
            f2c = torch.arange(num_cls, dtype=torch.long, device=device) % n_coarse
            f2b = torch.tensor([1 if i < num_cls // 2 else 0 for i in range(num_cls)], dtype=torch.long, device=device)
            sum_c2_pos = 50
            ch2 = 0.5
            ch20 = 1.0 / float(n_coarse)
            ch100 = 1.0 / float(num_cls)
        mat_c = torch.zeros(num_cls, n_coarse, device=device)
        mat_c[torch.arange(num_cls, device=device), f2c] = 1.0
        mat_b = torch.zeros(num_cls, 2, device=device)
        mat_b[torch.arange(num_cls, device=device), f2b] = 1.0
        return {
            "num_classes": num_cls,
            "f2c": f2c,
            "f2b": f2b,
            "mat_c": mat_c,
            "mat_b": mat_b,
            "c_sizes": mat_c.sum(0).clamp_min(1.0),
            "b_sizes": mat_b.sum(0).clamp_min(1.0),
            "sum_c2_pos": sum_c2_pos,
            "ch2": ch2,
            "ch20": ch20,
            "ch100": ch100,
        }

    @torch.no_grad()
    def eval_hierarchy(
        model: nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_name: str,
        hier: dict[str, Any],
        bsz: int,
    ) -> dict[str, float]:
        model.eval()
        n = int(x.shape[0])
        num_cls = int(hier["num_classes"])
        f2c, f2b = hier["f2c"], hier["f2b"]
        mat_c, mat_b = hier["mat_c"], hier["mat_b"]
        c_sizes, b_sizes = hier["c_sizes"], hier["b_sizes"]

        tot_loss, ok2, ok20, ok100 = 0.0, 0, 0, 0
        g2_l, g20_l, g100_l = [], [], []
        sq_coarse, sq_fine, sum_fisher = 0.0, 0.0, 0.0

        for i in range(0, n, bsz):
            xb, yb = x[i : i + bsz], y[i : i + bsz]
            logits = model(xb)
            tot_loss += float(loss_fn(logits, yb, loss_name, num_cls).item()) * int(xb.shape[0])

            ok100 += int((logits.argmax(1) == yb).sum().item())
            zt = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
            zm = logits.clone().scatter_(1, yb.unsqueeze(1), -1e9)
            g100_l.append((zt - zm.max(1).values).cpu())

            probs = F.softmax(logits, dim=1).clamp_min(1e-12)
            yc20 = f2c[yb]
            lp20 = (probs @ mat_c).clamp_min(1e-12).log()
            ok20 += int((lp20.argmax(1) == yc20).sum().item())
            z20 = lp20.gather(1, yc20.unsqueeze(1)).squeeze(1)
            m20 = lp20.clone().scatter_(1, yc20.unsqueeze(1), -1e9)
            g20_l.append((z20 - m20.max(1).values).cpu())

            yc2 = f2b[yb]
            pb = (probs @ mat_b).clamp_min(1e-12)
            lp2 = pb.log()
            ok2 += int((lp2.argmax(1) == yc2).sum().item())
            g2_l.append((lp2.gather(1, yc2.unsqueeze(1)).squeeze(1) - lp2.gather(1, (1 - yc2).unsqueeze(1)).squeeze(1)).cpu())

            y_oh = F.one_hot(yb, num_classes=num_cls).to(dtype=logits.dtype)
            if loss_name in ("cross_entropy", "ce"):
                r_raw = probs - y_oh
                sum_fisher += float((4.0 * pb[:, 0] * pb[:, 1]).sum().item())
            else:
                r_raw = logits - y_oh
                sum_fisher += float(xb.shape[0])
            r0 = r_raw - r_raw.mean(dim=1, keepdim=True)
            proj_c = ((r0 @ mat_c) / c_sizes.unsqueeze(0))[:, f2c]
            proj_b = ((r0 @ mat_b) / b_sizes.unsqueeze(0))[:, f2b]
            r_c20_only = proj_c - proj_b
            r_fine = r0 - proj_c
            sq_coarse += float((proj_b.pow(2).sum() + r_c20_only.pow(2).sum()).item())
            sq_fine += float(r_fine.pow(2).sum().item())

        acc2, acc20, acc100 = ok2 / max(1, n), ok20 / max(1, n), ok100 / max(1, n)
        ch2, ch20, ch100 = hier["ch2"], hier["ch20"], hier["ch100"]
        g100_all = torch.cat(g100_l).float()
        return {
            "loss": tot_loss / max(1, n),
            "acc_c2": acc2,
            "acc_c20": acc20,
            "acc_c100": acc100,
            "gain_c2": (acc2 - ch2) / (1.0 - ch2),
            "gain_c20": (acc20 - ch20) / (1.0 - ch20),
            "gain_c100": (acc100 - ch100) / (1.0 - ch100),
            "gamma_c2": float(torch.quantile(torch.cat(g2_l).float(), 0.50).item()),
            "gamma_c20": float(torch.quantile(torch.cat(g20_l).float(), 0.50).item()),
            "gamma_c100": float(torch.quantile(g100_all, 0.50).item()),
            "margin_p10": float(torch.quantile(g100_all, 0.10).item()),
            "coarse_to_fine_grad_ratio": math.sqrt(sq_coarse / max(1, n)) / (math.sqrt(sq_fine / max(1, n)) + 1e-12),
            "coarse_fisher_attenuation": sum_fisher / max(1, n),
        }

    def flat_params(model: nn.Module) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in model.parameters()])

    def set_flat_params(model: nn.Module, vec: torch.Tensor) -> None:
        off = 0
        with torch.no_grad():
            for p in model.parameters():
                n = p.numel()
                p.copy_(vec[off : off + n].view_as(p))
                off += n

    def grad_vec(model: nn.Module, xb: torch.Tensor, yb: torch.Tensor, loss_name: str, num_cls: int) -> torch.Tensor:
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb), yb, loss_name, num_cls)
        gs = torch.autograd.grad(loss, list(model.parameters()), create_graph=False)
        return torch.cat([g.detach().reshape(-1) for g in gs])

    def top_hessian_eig(
        model: nn.Module,
        xb: torch.Tensor,
        yb: torch.Tensor,
        loss_name: str,
        num_cls: int,
        n_iter: int,
        seed: int,
    ) -> float:
        model.eval()
        params = list(model.parameters())
        p_dim = sum(p.numel() for p in params)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        v = torch.randn(p_dim, generator=gen, dtype=xb.dtype).to(device)
        v = v / (v.norm() + 1e-12)
        lam = 0.0
        for _ in range(n_iter):
            model.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb, loss_name, num_cls)
            gs = torch.autograd.grad(loss, params, create_graph=True)
            gv = torch.dot(torch.cat([g.reshape(-1) for g in gs]), v)
            hv = torch.autograd.grad(gv, params, retain_graph=False)
            w = torch.cat([h.detach().reshape(-1) for h in hv])
            lam = float(torch.dot(v, w).item())
            wn = float(w.norm().item())
            if wn < 1e-12 or not math.isfinite(wn):
                break
            v = w / wn
        model.zero_grad(set_to_none=True)
        return lam

    def commutator_norm(
        model: nn.Module,
        b1: tuple[torch.Tensor, torch.Tensor],
        b2: tuple[torch.Tensor, torch.Tensor],
        eta: float,
        loss_name: str,
        num_cls: int,
    ) -> float:
        model.eval()
        th0 = flat_params(model).clone()
        g1 = grad_vec(model, b1[0], b1[1], loss_name, num_cls)
        g2 = grad_vec(model, b2[0], b2[1], loss_name, num_cls)
        set_flat_params(model, th0 - eta * g1)
        g2_1 = grad_vec(model, b2[0], b2[1], loss_name, num_cls)
        set_flat_params(model, th0 - eta * g2)
        g1_2 = grad_vec(model, b1[0], b1[1], loss_name, num_cls)
        set_flat_params(model, th0)
        model.zero_grad(set_to_none=True)
        d12 = -eta * (g1 + g2_1)
        d21 = -eta * (g2 + g1_2)
        denom = max(eta * (float(g1.norm().item()) + float(g2.norm().item())), 1e-12)
        return float((d12 - d21).norm().item()) / denom

    @torch.no_grad()
    def knn_valley_pairs(reps: torch.Tensor, b_probe: int, n_pairs: int, seed: int) -> tuple[list[Any], list[Any]]:
        n_p = int(reps.shape[0])
        dists = torch.cdist(reps.detach().reshape(n_p, -1).float(), reps.detach().reshape(n_p, -1).float()).cpu()
        rng = random.Random(seed)
        anchors = [rng.randrange(n_p) for _ in range(n_pairs)]
        intra, inter = [], []
        for idx_a, anc in enumerate(anchors):
            ord_a = torch.argsort(dists[anc])
            nn2b = ord_a[: 2 * b_probe]
            intra.append((nn2b[0::2].to(device), nn2b[1::2].to(device)))
            b1 = ord_a[:b_probe]
            b1_set = set(b1.tolist())
            far_anc = int(ord_a[max(1, n_p - 1 - (idx_a % max(1, n_p // 4)))].item())
            ord_f = torch.argsort(dists[far_anc])
            b2 = torch.tensor([int(v.item()) for v in ord_f if int(v.item()) not in b1_set][:b_probe], dtype=torch.long)
            inter.append((b1.to(device), b2.to(device)))
        return intra, inter

    if mode == "smoke":
        t0 = time.time()
        set_seed(153)
        c_in, h_img, w_img, b_tr, n_te, n_pool, n_cls = 3, 11, 13, 7, 17, 29, 6
        gen = torch.Generator(device="cpu").manual_seed(15301)
        x_tr = (2.0 * torch.rand(n_pool, c_in, h_img, w_img, generator=gen) - 1.0).to(device)
        y_tr = (torch.arange(n_pool, dtype=torch.long) % n_cls).to(device)
        x_te = (2.0 * torch.rand(n_te, c_in, h_img, w_img, generator=gen) - 1.0).to(device)
        y_te = (torch.arange(n_te, dtype=torch.long) % n_cls).to(device)
        hier_sm = build_hier(n_cls)

        for m_cfg in cfg["models"]:
            for l_name, lr_sm in (("cross_entropy", 0.002), ("mse", 0.025)):
                m = build_model(m_cfg, c_in, h_img, w_img, n_cls, tiny=True).to(device)
                opt = torch.optim.SGD(m.parameters(), lr=lr_sm, momentum=0.0, weight_decay=0.0)
                opt.zero_grad(set_to_none=True)
                loss_fn(m(x_tr[:b_tr]), y_tr[:b_tr], l_name, n_cls).backward()
                opt.step()
                s0 = commutator_norm(m, (x_tr[:b_tr], y_tr[:b_tr]), (x_tr[:b_tr].clone(), y_tr[:b_tr].clone()), lr_sm, l_name, n_cls)
                assert s0 < 1e-6, f"S0 failed on {m_cfg['tag']}: {s0}"
                lam = top_hessian_eig(m, x_tr[:b_tr], y_tr[:b_tr], l_name, n_cls, n_iter=2, seed=153)
                assert math.isfinite(lam)
                ev = eval_hierarchy(m, x_te, y_te, l_name, hier_sm, bsz=b_tr)
                assert math.isfinite(ev["gain_c2"])

        with tempfile.TemporaryDirectory() as tmpdir:
            tr = Path(tmpdir)
            n1, fd, n2 = tr / "n1", tr / "drive", tr / "n2"
            sm_specs = build_all_specs(cfg)[:2]
            rk0 = make_run_key(sm_specs[0])
            sk0 = make_safe_key(rk0)
            ov = {
                "specs": sm_specs,
                "dataset_bundle": (x_tr, y_tr, x_te, y_te, n_cls),
                "tiny_models": True,
                "probe_epochs": [0, 2, 4],
                "valley_num_pairs": 1,
                "valley_batch_size": 3,
                "probe_pool_size": 18,
                "hessian_batch_size": 5,
                "hessian_power_iters": 2,
                "batch_size": 7,
                "checkpoint_every": 2,
            }
            _run_pytorch_engine(cfg, "full", n1, tr / "d", fd, 4, True, 2, 0, {**ov, "crash_ep": 2})
            assert (fd / "resume" / f"{sk0}.pt").is_file()
            _run_pytorch_engine(cfg, "full", n2, tr / "d", fd, 4, True, 2, 0, ov)
            assert not (fd / "resume" / f"{sk0}.pt").exists()
            _run_pytorch_engine(cfg, "full", n2, tr / "d", fd, 4, True, 2, 1, ov)
            agg = aggregate_shards(cfg, n2, num_shards=2)
            assert agg["n_runs_completed"] == 2
            if out_dir is not None and out_dir.resolve() != DEFAULT_RESULTS_DIR.resolve():
                out_dir.mkdir(parents=True, exist_ok=True)
                for fn in ("result.json", f"{cfg['exp_id']}_data.npz", f"{cfg['exp_id']}_meta.json",
                           f"metrics_{cfg['exp_id']}.jsonl.gz", f"learning_curves_{cfg['exp_id']}.jsonl.gz"):
                    if (n2 / fn).is_file():
                        shutil.copy2(n2 / fn, out_dir / fn)
        print(
            f"[SMOKE PASS] {cfg['exp_id']} (pytorch, device={device}) verified 50:50 C=2, all 4 models, "
            f"S0 < 1e-6, 2-node failover & 2-shard aggregate in {time.time() - t0:.2f}s",
            flush=True,
        )
        return {}

    # Full shard execution
    t_all = time.time()
    ov = _selftest_overrides or {}
    is_selftest = _selftest_overrides is not None
    exp_id = str(cfg["exp_id"])
    opt_cfg = cfg["optimization"]
    pr_cfg = cfg["probes"]

    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume"
    resume_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_shard{shard_id}of{num_shards}" if num_shards > 1 else ""
    prefix = f"{exp_id}{suffix}"
    ckpt_name = f"checkpoints_{prefix}.jsonl"
    curves_name = f"learning_curves_{prefix}.jsonl"
    metrics_name = f"metrics_{prefix}.jsonl"
    result_name = f"result{suffix}.json"
    owned_files = [ckpt_name, curves_name, metrics_name, f"{prefix}_data.npz", f"{prefix}_meta.json", result_name]

    all_specs = ov.get("specs", build_all_specs(cfg))
    all_keys = [make_run_key(s) for s in all_specs]
    my_specs = [(i, s) for i, s in enumerate(all_specs) if i % num_shards == shard_id]
    my_safe = {make_safe_key(make_run_key(s)) for _, s in my_specs}

    if resume and drive_dir is not None:
        hydrate_from_drive(out_dir, drive_dir, my_safe)

    resume_epochs: dict[str, int] = {}
    if resume:
        completed_ledger = load_completed_runs_ledger(out_dir, exp_id)
        done_keys = set(completed_ledger.keys())
        for pt in sorted(resume_dir.glob("*.pt")):
            try:
                ck = torch.load(pt, map_location="cpu", weights_only=False)
                rk, ep = ck.get("run_key"), ck.get("epoch")
                if isinstance(rk, str) and isinstance(ep, int) and rk not in done_keys:
                    resume_epochs[rk] = ep
                else:
                    pt.unlink(missing_ok=True)
                    if drive_dir is not None:
                        (drive_dir / "resume" / pt.name).unlink(missing_ok=True)
            except Exception:
                pt.unlink(missing_ok=True)
        sanitize_jsonl_in_place(out_dir / curves_name, done_keys, resume_epochs)
        sanitize_jsonl_in_place(out_dir / metrics_name, done_keys, resume_epochs)
    else:
        completed_ledger, done_keys = {}, set()
        for fn in owned_files:
            (out_dir / fn).unlink(missing_ok=True)

    raw_pe = ov.get("probe_epochs", pr_cfg["epochs"])
    probe_epochs = sorted(set(int(e) for e in raw_pe if int(e) <= max_epochs) | {0, max_epochs})

    store = StructuredNPZStore(
        out_dir=out_dir,
        prefix=prefix,
        axes={"run_id": all_keys, "epoch": list(range(max_epochs + 1)), "probe_epoch": probe_epochs},
        arrays_spec={
            "curves": (["run_id", "epoch"], CURVE_COLUMNS, "float32"),
            "probes": (["run_id", "probe_epoch"], PROBE_COLUMNS, "float32"),
        },
        extra_meta={"exp_id": exp_id, "num_shards": num_shards, "shard_id": shard_id},
    )

    for g_idx, rk in enumerate(all_keys):
        if rk not in done_keys:
            allow = resume_epochs.get(rk, -1)
            if allow + 1 <= max_epochs:
                store.arrays["curves"][g_idx, allow + 1 :, :] = np.nan
            for pi, pv in enumerate(probe_epochs):
                if pv > allow:
                    store.arrays["probes"][g_idx, pi, :] = np.nan

    ds_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
    hier_cache: dict[str, Any] | None = None
    runs_done: list[dict[str, Any]] = []
    max_s0_ctrl = 0.0
    last_sync = time.time()

    ckpt_every = int(ov.get("checkpoint_every", opt_cfg.get("checkpoint_every_epochs", 10)))
    sync_sec = float(opt_cfg.get("drive_sync_interval_sec", 60.0))
    subeos_thr = float(pr_cfg.get("subeos_threshold", 0.85))
    hit_thr = float(pr_cfg.get("gain_hit_threshold", 0.25))

    for loc_i, (g_idx, spec) in enumerate(my_specs, 1):
        rk = make_run_key(spec)
        sk = make_safe_key(rk)
        mid_pt = resume_dir / f"{sk}.pt"

        if resume and rk in done_keys:
            rec = completed_ledger[rk]
            if isinstance(rec.get("run_summary"), dict):
                runs_done.append(rec["run_summary"])
            max_s0_ctrl = max(max_s0_ctrl, float(rec.get("max_s0_ctrl", 0.0)))
            store.mark_done(rk)
            continue

        if ds_cache is None:
            if "dataset_bundle" in ov:
                ds_cache = ov["dataset_bundle"]
            else:
                import torchvision

                eff_data_dir = data_dir
                if not (eff_data_dir / "cifar-100-python" / "train").is_file():
                    for cand_cache in (
                        Path("/content/data"),
                        Path("/content/drive/MyDrive/10-chamber-cache/data"),
                        Path("/content/drive/MyDrive/coherent-fitting-cache/data"),
                    ):
                        if (cand_cache / "cifar-100-python" / "train").is_file():
                            eff_data_dir = cand_cache
                            break
                eff_data_dir.mkdir(parents=True, exist_ok=True)
                lock_p = eff_data_dir / ".cifar100_download.lock"
                while not ((eff_data_dir / "cifar-100-python" / "train").is_file() and not lock_p.exists()):
                    try:
                        fd_l = os.open(str(lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    except FileExistsError:
                        time.sleep(1.5)
                        continue
                    try:
                        os.close(fd_l)
                        if not (eff_data_dir / "cifar-100-python" / "train").is_file():
                            _ = torchvision.datasets.CIFAR100(root=str(eff_data_dir), train=True, download=True)
                            _ = torchvision.datasets.CIFAR100(root=str(eff_data_dir), train=False, download=True)
                        break
                    finally:
                        lock_p.unlink(missing_ok=True)
                ds_tr = torchvision.datasets.CIFAR100(root=str(eff_data_dir), train=True, download=False)
                ds_te = torchvision.datasets.CIFAR100(root=str(eff_data_dir), train=False, download=False)
                n_tr_cfg = int(cfg["data"]["n_train"])
                per_cls = n_tr_cfg // 100
                rng = random.Random(int(cfg["data"]["subset_seed"]))
                by_c: list[list[int]] = [[] for _ in range(100)]
                for idx_s, c_id in enumerate(ds_tr.targets):
                    by_c[int(c_id)].append(idx_s)
                chosen: list[int] = []
                for c_id in range(100):
                    rng.shuffle(by_c[c_id])
                    chosen.extend(by_c[c_id][:per_cls])
                rng.shuffle(chosen)
                idx_np = np.asarray(chosen, dtype=np.int64)
                x_tr = (torch.from_numpy(np.asarray(ds_tr.data[idx_np], dtype=np.float32)).permute(0, 3, 1, 2).contiguous().mul_(2.0 / 255.0).sub_(1.0)).to(device)
                y_tr = torch.from_numpy(np.asarray(ds_tr.targets, dtype=np.int64)[idx_np]).to(device=device, dtype=torch.long)
                x_te = (torch.from_numpy(np.asarray(ds_te.data, dtype=np.float32)).permute(0, 3, 1, 2).contiguous().mul_(2.0 / 255.0).sub_(1.0)).to(device)
                y_te = torch.from_numpy(np.asarray(ds_te.targets, dtype=np.int64)).to(device=device, dtype=torch.long)
                ds_cache = (x_tr, y_tr, x_te, y_te, 100)
            hier_cache = build_hier(ds_cache[4])

        assert ds_cache is not None and hier_cache is not None
        x_tr, y_tr, x_te, y_te, num_cls = ds_cache
        n_tr = int(x_tr.shape[0])
        in_ch, img_h, img_w = int(x_tr.shape[1]), int(x_tr.shape[2]), int(x_tr.shape[3])

        seed = int(spec["seed"])
        lr = float(spec["lr"])
        loss_name = str(spec["loss"])
        bsz = min(int(ov.get("batch_size", opt_cfg["batch_size"])), n_tr)
        eval_bsz = int(opt_cfg.get("eval_batch_size", 1000))
        pool_sz = min(int(ov.get("probe_pool_size", pr_cfg["probe_pool_size"])), n_tr)
        b_pr = min(int(ov.get("valley_batch_size", pr_cfg.get("valley_batch_size", 32))), pool_sz // 2)
        n_pairs = int(ov.get("valley_num_pairs", pr_cfg.get("valley_num_pairs", 6)))
        h_bsz = min(int(ov.get("hessian_batch_size", pr_cfg.get("hessian_batch_size", 64))), pool_sz)
        h_iters = int(ov.get("hessian_power_iters", pr_cfg["hessian_power_iters"]))

        m_tags = [str(m["tag"]) for m in cfg["models"]]
        set_seed(153000 + seed * 101 + m_tags.index(str(spec["model_tag"])) * 17)
        model = build_model(spec, in_ch, img_h, img_w, num_cls, tiny=bool(ov.get("tiny_models", False))).to(device)
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=float(spec["momentum"]), weight_decay=float(spec["weight_decay"]))
        assert opt.param_groups[0]["momentum"] == 0.0 and opt.param_groups[0]["weight_decay"] == 0.0

        g_pool = torch.Generator(device="cpu").manual_seed(153400 + seed * 59)
        p_idx = torch.randperm(n_tr, generator=g_pool)[:pool_sz].to(device)
        x_pool, y_pool = x_tr[p_idx], y_tr[p_idx]
        in_intra, in_inter = knn_valley_pairs(x_pool, b_pr, n_pairs, 15320 + seed * 71)

        rng_p = random.Random(15310 + seed * 137)
        f2b_p = hier_cache["f2b"][y_pool].detach().cpu().tolist()
        pos_i = [i for i, b in enumerate(f2b_p) if int(b) == 1] or list(range(max(1, pool_sz // 2)))
        neg_i = [i for i, b in enumerate(f2b_p) if int(b) == 0] or list(range(max(1, pool_sz // 2), pool_sz))
        s0_pairs, rand_pairs, cm_pairs, cd_pairs = [], [], [], []
        for k_i in range(n_pairs):
            pm = list(range(pool_sz))
            rng_p.shuffle(pm)
            r1 = torch.tensor(pm[:b_pr], dtype=torch.long, device=device)
            r2 = torch.tensor(pm[b_pr : 2 * b_pr], dtype=torch.long, device=device)
            s0_pairs.append((r1, r1.clone()))
            rand_pairs.append((r1, r2))
            dom = list(pos_i if k_i % 2 == 0 else neg_i)
            rng_p.shuffle(dom)
            cm1 = torch.tensor([dom[j % len(dom)] for j in range(b_pr)], dtype=torch.long, device=device)
            cm2 = torch.tensor([dom[(j + b_pr) % len(dom)] for j in range(b_pr)], dtype=torch.long, device=device)
            cm_pairs.append((cm1, cm2))
            ps, ns = list(pos_i), list(neg_i)
            rng_p.shuffle(ps)
            rng_p.shuffle(ns)
            cd1 = torch.tensor([ps[j % len(ps)] for j in range(b_pr)], dtype=torch.long, device=device)
            cd2 = torch.tensor([ns[j % len(ns)] for j in range(b_pr)], dtype=torch.long, device=device)
            cd_pairs.append((cd1, cd2))

        start_ep, elapsed_prev, run_max_s0, best_g100, diverged = 0, 0.0, 0.0, -2.0, False
        run_curves: list[dict[str, Any]] = []
        run_probes: list[dict[str, Any]] = []
        t_run = time.time()

        if resume and rk in resume_epochs and mid_pt.is_file():
            ck = torch.load(mid_pt, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            start_ep = int(ck["epoch"]) + 1
            run_curves = list(ck["curves"])
            run_probes = list(ck["probes"])
            run_max_s0 = float(ck["max_s0"])
            best_g100 = float(ck["best_g100"])
            diverged = bool(ck["diverged"])
            elapsed_prev = float(ck["elapsed"])
            store.arrays["curves"][g_idx] = ck["c_slice"]
            store.arrays["curves"][g_idx, start_ep:, :] = np.nan
            store.arrays["probes"][g_idx] = ck["p_slice"]

        for ep in range(start_ep, max_epochs + 1):
            step_nrm, grad_nrm = 0.0, 0.0
            if ep > 0 and not diverged:
                model.train()
                wb = flat_params(model)
                gns: list[float] = []
                g_ep = torch.Generator(device="cpu").manual_seed(153800 + seed * 1009 + ep)
                perm = torch.randperm(n_tr, generator=g_ep).to(device)
                for i in range(0, n_tr, bsz):
                    idx_b = perm[i : i + bsz]
                    opt.zero_grad(set_to_none=True)
                    lv = loss_fn(model(x_tr[idx_b]), y_tr[idx_b], loss_name, num_cls)
                    if not torch.isfinite(lv) or float(lv.item()) > 1e5:
                        diverged = True
                        break
                    lv.backward()
                    gn = math.sqrt(max(0.0, sum(float((p.grad.detach() ** 2).sum().item()) for p in model.parameters() if p.grad is not None)))
                    if not math.isfinite(gn) or gn > 1e6:
                        diverged = True
                        break
                    gns.append(gn)
                    opt.step()
                step_nrm = float((flat_params(model) - wb).norm().item())
                grad_nrm = float(np.mean(gns)) if gns else 0.0

            wn = float(flat_params(model).norm().item())
            if not math.isfinite(wn):
                diverged = True

            if not diverged:
                tr_ev = eval_hierarchy(model, x_tr, y_tr, loss_name, hier_cache, eval_bsz)
                te_ev = eval_hierarchy(model, x_te, y_te, loss_name, hier_cache, eval_bsz)
                if not (math.isfinite(tr_ev["loss"]) and math.isfinite(te_ev["loss"])):
                    diverged = True

            if diverged:
                nv = float("nan")
                tr_ev = {k: nv for k in ("loss", "acc_c2", "acc_c20", "acc_c100", "margin_p10", "coarse_to_fine_grad_ratio", "coarse_fisher_attenuation")}
                te_ev = {k: nv for k in ("loss", "acc_c2", "acc_c20", "acc_c100", "gain_c2", "gain_c20", "gain_c100", "gamma_c2", "gamma_c20", "gamma_c100")}
            else:
                best_g100 = max(best_g100, te_ev["gain_c100"])

            c_rec: dict[str, Any] = {
                "exp_id": exp_id,
                "run_key": rk,
                "condition": spec["condition"],
                "model_tag": spec["model_tag"],
                "loss": loss_name,
                "lr": lr,
                "seed": seed,
                "epoch": ep,
                "train_loss": tr_ev["loss"],
                "test_loss": te_ev["loss"],
                "train_acc_c2": tr_ev["acc_c2"],
                "train_acc_c20": tr_ev["acc_c20"],
                "train_acc_c100": tr_ev["acc_c100"],
                "test_acc_c2": te_ev["acc_c2"],
                "test_acc_c20": te_ev["acc_c20"],
                "test_acc_c100": te_ev["acc_c100"],
                "gain_c2": te_ev["gain_c2"],
                "gain_c20": te_ev["gain_c20"],
                "gain_c100": te_ev["gain_c100"],
                "gamma_c2": te_ev["gamma_c2"],
                "gamma_c20": te_ev["gamma_c20"],
                "gamma_c100": te_ev["gamma_c100"],
                "margin_p10": tr_ev["margin_p10"],
                "coarse_to_fine_grad_ratio": tr_ev["coarse_to_fine_grad_ratio"],
                "coarse_fisher_attenuation": tr_ev["coarse_fisher_attenuation"],
                "weight_norm": wn,
                "grad_norm": grad_nrm,
                "rel_step_norm": step_nrm / max(wn, 1e-12) if math.isfinite(wn) else float("nan"),
                "diverged": 1.0 if diverged else 0.0,
            }
            run_curves.append(c_rec)
            with (out_dir / curves_name).open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(sanitize_json(c_rec)) + "\n")
            store.arrays["curves"][g_idx, ep, :] = [float(c_rec[m]) for m in CURVE_COLUMNS]

            if ep in probe_epochs and not diverged:
                lam_h = top_hessian_eig(model, x_pool[:h_bsz], y_pool[:h_bsz], loss_name, num_cls, h_iters, 153 + seed * 19 + ep)
                eos_r = (lr * lam_h) / 2.0
                with torch.no_grad():
                    model.eval()
                    h_pool = model.extract_features(x_pool)
                ft_intra, ft_inter = knn_valley_pairs(h_pool, b_pr, n_pairs, 15350 + seed * 43 + ep)

                def _eval_pairs(plist: list[Any], track_s0: bool = False) -> float:
                    nonlocal run_max_s0
                    vals = []
                    for i1, i2 in plist:
                        v = commutator_norm(model, (x_pool[i1], y_pool[i1]), (x_pool[i2], y_pool[i2]), lr, loss_name, num_cls)
                        vals.append(v)
                        if track_s0:
                            run_max_s0 = max(run_max_s0, v)
                    return float(np.mean(vals))

                p_rec: dict[str, Any] = {
                    "exp_id": exp_id,
                    "run_key": rk,
                    "condition": spec["condition"],
                    "model_tag": spec["model_tag"],
                    "loss": loss_name,
                    "lr": lr,
                    "seed": seed,
                    "epoch": ep,
                    "lam_max_H": lam_h,
                    "eos_ratio": eos_r,
                    "is_genuine_subeos": 1.0 if eos_r < subeos_thr else 0.0,
                    "S0_identical_ctrl": _eval_pairs(s0_pairs, track_s0=True),
                    "S_knn_input_norm": _eval_pairs(in_intra),
                    "S_knn_input_inter_norm": _eval_pairs(in_inter),
                    "S_knn_feat_norm": _eval_pairs(ft_intra),
                    "S_knn_feat_inter_norm": _eval_pairs(ft_inter),
                    "S_cross_random_norm": _eval_pairs(rand_pairs),
                    "S_coarse_matched_norm": _eval_pairs(cm_pairs),
                    "S_coarse_disjoint_norm": _eval_pairs(cd_pairs),
                    "gain_c2": te_ev["gain_c2"],
                    "gain_c20": te_ev["gain_c20"],
                    "gain_c100": te_ev["gain_c100"],
                    "gamma_c2": te_ev["gamma_c2"],
                    "gamma_c20": te_ev["gamma_c20"],
                    "gamma_c100": te_ev["gamma_c100"],
                    "coarse_to_fine_grad_ratio": tr_ev["coarse_to_fine_grad_ratio"],
                    "coarse_fisher_attenuation": tr_ev["coarse_fisher_attenuation"],
                }
                run_probes.append(p_rec)
                with (out_dir / metrics_name).open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(sanitize_json(p_rec)) + "\n")
                pe_i = store.axis_index["probe_epoch"][ep]
                store.arrays["probes"][g_idx, pe_i, :] = [float(p_rec[m]) for m in PROBE_COLUMNS]

            if ep > 0 and (ep % ckpt_every == 0) and ep < max_epochs and not diverged:
                store.save()
                tmp_pt = mid_pt.with_suffix(".tmp")
                torch.save(
                    {
                        "run_key": rk,
                        "epoch": ep,
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "opt": opt.state_dict(),
                        "curves": run_curves,
                        "probes": run_probes,
                        "c_slice": store.arrays["curves"][g_idx].copy(),
                        "p_slice": store.arrays["probes"][g_idx].copy(),
                        "max_s0": run_max_s0,
                        "best_g100": best_g100,
                        "diverged": diverged,
                        "elapsed": elapsed_prev + (time.time() - t_run),
                    },
                    tmp_pt,
                )
                os.replace(tmp_pt, mid_pt)
                sync_to_drive(out_dir, drive_dir, owned_files, active_resume_pt=mid_pt)
                last_sync = time.time()
                if ov.get("crash_ep") == ep:
                    return {}
            elif (time.time() - last_sync) >= sync_sec:
                store.save()
                sync_to_drive(out_dir, drive_dir, owned_files, active_resume_pt=(mid_pt if mid_pt.is_file() else None))
                last_sync = time.time()

            if diverged:
                break

        max_s0_ctrl = max(max_s0_ctrl, run_max_s0)
        wall = elapsed_prev + (time.time() - t_run)

        def _hit(col: str) -> int:
            for r in run_curves:
                v = r.get(col)
                if v is not None and math.isfinite(float(v)) and float(v) >= hit_thr:
                    return int(r["epoch"])
            return max_epochs + 1

        ep0 = run_curves[0] if run_curves else {}
        ep20_l = [r for r in run_curves if int(r["epoch"]) == min(20, max_epochs)]
        ep20 = ep20_l[-1] if ep20_l else (run_curves[-1] if run_curves else {})
        fin = run_curves[-1] if run_curves else {}
        fp = run_probes[-1] if run_probes else {}
        post_eos = [float(p["eos_ratio"]) for p in run_probes if int(p["epoch"]) >= 2 and math.isfinite(float(p["eos_ratio"]))]

        summary: dict[str, Any] = {
            **spec,
            "run_key": rk,
            "final_epoch": int(fin.get("epoch", 0)),
            "diverged": bool(diverged),
            "ep0_gain_c2": ep0.get("gain_c2"),
            "ep20_gain_c2": ep20.get("gain_c2"),
            "ep20_gain_c20": ep20.get("gain_c20"),
            "ep20_gain_c100": ep20.get("gain_c100"),
            "final_gain_c2": fin.get("gain_c2"),
            "final_gain_c20": fin.get("gain_c20"),
            "final_gain_c100": fin.get("gain_c100"),
            "best_gain_c100": best_g100,
            "t_hit_c2": _hit("gain_c2"),
            "t_hit_c20": _hit("gain_c20"),
            "t_hit_c100": _hit("gain_c100"),
            "post_init_eos_ratio_mean": _mean_finite(post_eos),
            "final_coarse_fisher_attenuation": fin.get("coarse_fisher_attenuation"),
            "final_coarse_to_fine_grad_ratio": fin.get("coarse_to_fine_grad_ratio"),
            "max_S0_identical_ctrl": run_max_s0,
            "wall_time_sec": round(wall, 2),
            "final_probe": {k: fp.get(k) for k in ("epoch", *PROBE_COLUMNS) if k in fp},
            "learning_curves": [
                {k: r[k] for k in ("epoch", "train_loss", "test_loss", "gain_c2", "gain_c20", "gain_c100")}
                for r in run_curves
            ],
        }
        with (out_dir / ckpt_name).open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(sanitize_json({"run_key": rk, "status": "done", "max_s0_ctrl": run_max_s0, "run_summary": summary})) + "\n")
            lf.flush()
            os.fsync(lf.fileno())
        done_keys.add(rk)
        runs_done.append(summary)
        store.mark_done(rk)
        store.save()
        write_objective_result_json(
            out_dir / result_name, cfg, "partial", max_epochs, probe_epochs, num_shards, shard_id,
            len(all_specs), len(my_specs), runs_done, max_s0_ctrl, int(hier_cache["sum_c2_pos"]), time.time() - t_all
        )
        mid_pt.unlink(missing_ok=True)
        if drive_dir is not None:
            (drive_dir / "resume" / mid_pt.name).unlink(missing_ok=True)
        sync_to_drive(out_dir, drive_dir, owned_files)
        if not is_selftest:
            g2_v = float(summary["final_gain_c2"]) if summary["final_gain_c2"] is not None else float("nan")
            g20_v = float(summary["final_gain_c20"]) if summary["final_gain_c20"] is not None else float("nan")
            g100_v = float(summary["final_gain_c100"]) if summary["final_gain_c100"] is not None else float("nan")
            eos_v = float(fp["eos_ratio"]) if fp.get("eos_ratio") is not None else float("nan")
            print(
                f"[DONE {loc_i}/{len(my_specs)}] {rk} g2={g2_v:.3f} "
                f"g20={g20_v:.3f} g100={g100_v:.3f} "
                f"eos={eos_v:.3f} S0={run_max_s0:.2e} ({wall:.1f}s)",
                flush=True,
            )

    _, sum_c2 = verify_and_build_c2_map(cfg)
    doc = write_objective_result_json(
        out_dir / result_name, cfg, "done", max_epochs, probe_epochs, num_shards, shard_id,
        len(all_specs), len(my_specs), runs_done, max_s0_ctrl, sum_c2, time.time() - t_all
    )
    sync_to_drive(out_dir, drive_dir, owned_files)
    gc.collect()
    return doc


# ==============================================================================
# Pre-Flight Smoke Self-Test (`<2s`, PyTorch on GPU Host / Stdlib Config Audit on Thin Host)
# ==============================================================================
def _write_minimal_npy_f4(shape: tuple[int, ...], values: list[float]) -> bytes:
    shape_str = f"({shape[0]},)" if len(shape) == 1 else "(" + ", ".join(str(d) for d in shape) + ")"
    hdr_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}"
    pad = 64 - ((10 + len(hdr_dict) + 1) % 64)
    hdr_bytes = (hdr_dict + (" " * pad) + "\n").encode("latin1")
    arr = array.array("f", values)
    if sys.byteorder != "little":
        arr.byteswap()
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr_bytes)) + hdr_bytes + arr.tobytes()


def run_smoke(cfg: dict[str, Any], out_dir: Path | None = None) -> None:
    t0 = time.time()
    fine_to_c2, sum_c2_pos = verify_and_build_c2_map(cfg)
    assert sum_c2_pos == 50 and len(fine_to_c2) == 100
    specs = build_all_specs(cfg)
    n_shards = int(cfg["sharding"]["num_shards"])
    assert len(specs) == 120 and n_shards == 6
    shard_counts = [sum(1 for i in range(len(specs)) if i % n_shards == s) for s in range(n_shards)]
    assert shard_counts == [20, 20, 20, 20, 20, 20], f"Unbalanced shards: {shard_counts}"

    try:
        import numpy  # noqa: F401
        import torch  # noqa: F401

        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        _run_pytorch_engine(
            cfg=cfg,
            mode="smoke",
            out_dir=out_dir or DEFAULT_RESULTS_DIR,
            data_dir=DEFAULT_DATA_DIR,
            drive_dir=None,
            max_epochs=4,
            resume=True,
            num_shards=1,
            shard_id=0,
        )
        return

    # Pure-stdlib pre-flight smoke when running on thin controller host without local PyTorch
    rng = random.Random(153)
    # 1. Verify exact 3-stage Pythagorean residual orthogonality in pure stdlib across 100 classes
    r_raw = [rng.gauss(0.0, 1.0) for _ in range(100)]
    mean_all = sum(r_raw) / 100.0
    r0 = [v - mean_all for v in r_raw]
    m_b = [sum(r0[c] for c in range(100) if fine_to_c2[c] == b) / 50.0 for b in (0, 1)]
    m_c = [sum(r0[c] for c in range(100) if CIFAR100_FINE_TO_COARSE[c] == g) / 5.0 for g in range(20)]
    r_b = [m_b[fine_to_c2[c]] for c in range(100)]
    r_c = [m_c[CIFAR100_FINE_TO_COARSE[c]] - r_b[c] for c in range(100)]
    r_f = [r0[c] - m_c[CIFAR100_FINE_TO_COARSE[c]] for c in range(100)]
    lhs = sum(v * v for v in r0)
    rhs = sum(v * v for v in r_b) + sum(v * v for v in r_c) + sum(v * v for v in r_f)
    assert abs(lhs - rhs) < 1e-9, f"Pythagorean orthogonality failed: {lhs} vs {rhs}"

    # 2. Verify exact 2-step finite-step SGD commutator S0_identical_ctrl == 0 on ReLU & tanh scalar/vector step
    for act_fn in (lambda z: max(0.0, z), math.tanh):
        w_init = [0.23, -0.41, 0.17]
        b1 = [0.5, -0.3, 0.8]

        def _step(w: list[float], x: list[float], eta: float) -> list[float]:
            z = sum(wi * xi for wi, xi in zip(w, x))
            a = act_fn(z)
            da = (1.0 if z > 0.0 else 0.0) if act_fn is not math.tanh else (1.0 - a * a)
            err = a - 1.0
            return [wi - eta * err * da * xi for wi, xi in zip(w, x)]

        d12 = _step(_step(w_init, b1, 0.006), list(b1), 0.006)
        d21 = _step(_step(w_init, list(b1), 0.006), b1, 0.006)
        s0_err = math.sqrt(sum((u - v) ** 2 for u, v in zip(d12, d21)))
        assert s0_err < 1e-12

    # 3. Verify 2-shard stdlib NPZ + JSON aggregation
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        exp_id = str(cfg["exp_id"])
        for s_id in (0, 1):
            sp = specs[s_id]
            rk = make_run_key(sp)
            pref = f"{exp_id}_shard{s_id}of2"
            vals = [float("nan")] * 4
            vals[s_id * 2] = 0.25 + 0.1 * s_id
            vals[s_id * 2 + 1] = 0.50 + 0.1 * s_id
            with zipfile.ZipFile(td / f"{pref}_data.npz", "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("curves.npy", _write_minimal_npy_f4((2, 2), vals))
            (td / f"{pref}_meta.json").write_text(
                json.dumps({"schema": "structured_npz_v1", "prefix": pref, "axes": {"run_id": [make_run_key(specs[0]), make_run_key(specs[1])]}, "done_runs": [rk]}),
                encoding="utf-8",
            )
            with (td / f"learning_curves_{pref}.jsonl").open("w", encoding="utf-8") as cf:
                cf.write(json.dumps({"exp_id": exp_id, "run_key": rk, "epoch": 0, "gain_c2": 0.0}) + "\n")
            with (td / f"metrics_{pref}.jsonl").open("w", encoding="utf-8") as mf:
                mf.write(json.dumps({"exp_id": exp_id, "run_key": rk, "epoch": 0, "S0_identical_ctrl": 0.0}) + "\n")
            write_objective_result_json(
                td / f"result_shard{s_id}of2.json", cfg, "done", 1, [0, 1], 2, s_id, 2, 1,
                [{**sp, "run_key": rk, "diverged": False, "max_S0_identical_ctrl": 0.0, "final_probe": {"S0_identical_ctrl": 0.0}}],
                0.0, sum_c2_pos, 0.1
            )
        agg = aggregate_shards(cfg, td, num_shards=2)
        assert agg["n_runs_completed"] == 2
        if out_dir is not None and out_dir.resolve() != DEFAULT_RESULTS_DIR.resolve():
            out_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("result.json", f"{exp_id}_data.npz", f"{exp_id}_meta.json",
                       f"metrics_{exp_id}.jsonl.gz", f"learning_curves_{exp_id}.jsonl.gz"):
                if (td / fn).is_file():
                    shutil.copy2(td / fn, out_dir / fn)

    print(
        f"[SMOKE PASS] {cfg['exp_id']} (stdlib-controller mode; full PyTorch smoke runs automatically on GPU host) "
        f"verified config.yaml (120 runs, 6x20 shards), exact 50:50 C=2, S0 < 1e-12 & 2-shard aggregate in {time.time() - t0:.2f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Thin config-driven runner for Trial 153 (Protocol v1.0)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.yaml.")
    parser.add_argument("--smoke-only", action="store_true", help="Run <2s pre-flight smoke test and exit.")
    parser.add_argument("--fast-smoke", action="store_true", help="Run fast smoke writing to --out-dir and exit 0.")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate K shard outputs into results/result.json.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Output directory.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset cache directory.")
    parser.add_argument("--drive-results-dir", type=str, default=None, help="Google Drive backup/hydration path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override total training epochs from config.yaml.")
    parser.add_argument("--resume", action="store_true", default=True, help="Hydrate and resume checkpoints.")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Start fresh ignoring checkpoints.")
    parser.add_argument("--num-shards", type=int, default=None, help="Total parallel shards (defaults to config.yaml).")
    parser.add_argument("--shard-id", type=int, default=0, help="0-indexed shard ID in [0, num_shards).")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.aggregate:
        aggregate_shards(cfg, args.out_dir, num_shards=args.num_shards)
        return

    num_shards = int(args.num_shards) if args.num_shards is not None else int(cfg["sharding"]["num_shards"])
    if num_shards < 1 or args.shard_id < 0 or args.shard_id >= num_shards:
        raise ValueError(f"Invalid shard_id={args.shard_id} for num_shards={num_shards}")

    max_epochs = int(args.epochs) if args.epochs is not None else int(cfg["optimization"]["epochs"])
    fast_env = os.environ.get("FAST_SMOKE", "").strip().lower() in ("1", "true", "yes")

    if args.fast_smoke or fast_env:
        run_smoke(cfg, out_dir=args.out_dir)
        return

    run_smoke(cfg, out_dir=None)
    if args.smoke_only:
        return

    raw_drive = args.drive_results_dir if args.drive_results_dir is not None else resolve_default_drive_dir(cfg)
    drive_dir = Path(raw_drive.strip()) if raw_drive.strip() else None

    _run_pytorch_engine(
        cfg=cfg,
        mode="full",
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        drive_dir=drive_dir,
        max_epochs=max_epochs,
        resume=args.resume,
        num_shards=num_shards,
        shard_id=args.shard_id,
    )


if __name__ == "__main__":
    main()
