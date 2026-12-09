#!/usr/bin/env python3
"""Lightweight structured .npz + meta.json store for coherent-fitting experiments (exp138+).

Replaces bloated multi-100MB .jsonl logs with dense float32/float16 compressed NumPy tensors:
  - <out_dir>/<prefix>_data.npz  : compressed float32 arrays (NaN for unpopulated/diverged entries)
  - <out_dir>/<prefix>_meta.json : tiny JSON describing axis names, axis values, and metric columns

Supports:
  - O(1) indexed writes for curves & probes (zero JSON serialization overhead)
  - Atomic checkpoint save (write tmp -> os.replace) & exact resume reload
  - Lossless shard concatenation / merging across parallel Colab GPUs
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


class StructuredNPZStore:
    """Manage dense multi-axis experiment tensors backed by compressed .npz + compact meta.json."""

    def __init__(
        self,
        out_dir: str | Path,
        prefix: str,
        axes: dict[str, list[Any]],
        arrays_spec: dict[str, tuple[list[str], list[str], str]],
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        """Initialize or resume a structured NPZ store.

        Args:
            out_dir: Directory to write <prefix>_data.npz and <prefix>_meta.json.
            prefix: File stem prefix (e.g. "exp138" or "exp138_s0").
            axes: Mapping axis_name -> ordered list of axis values (e.g. {"arch": ["FNN", "CNN"], "epoch": [0..60]}).
            arrays_spec: Mapping array_name -> (axis_names, metric_names, dtype_str).
                         Stored array has shape (*[len(axes[a]) for a in axis_names], len(metric_names)).
            extra_meta: Optional experiment provenance dict saved in meta.json.
        """
        self.out_dir = Path(out_dir)
        self.prefix = prefix
        self.npz_path = self.out_dir / f"{prefix}_data.npz"
        self.meta_path = self.out_dir / f"{prefix}_meta.json"

        self.axes: dict[str, list[Any]] = {k: list(v) for k, v in axes.items()}
        self.axis_index: dict[str, dict[Any, int]] = {
            k: {val: i for i, val in enumerate(vals)} for k, vals in self.axes.items()
        }
        self.arrays_spec = arrays_spec
        self.extra_meta = dict(extra_meta or {})
        self.done_runs: set[str] = set()

        self.arrays: dict[str, np.ndarray] = {}
        self.metric_index: dict[str, dict[str, int]] = {}
        for arr_name, (ax_names, metric_names, dtype_str) in arrays_spec.items():
            shape = tuple(len(self.axes[a]) for a in ax_names) + (len(metric_names),)
            dt = np.dtype(dtype_str)
            self.arrays[arr_name] = np.full(shape, np.nan, dtype=dt)
            self.metric_index[arr_name] = {m: i for i, m in enumerate(metric_names)}

        if self.npz_path.is_file() and self.meta_path.is_file():
            self._load_existing()

    def _load_existing(self) -> None:
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.done_runs = set(meta.get("done_runs", []))
        with np.load(self.npz_path, allow_pickle=False) as data:
            for arr_name in self.arrays:
                if arr_name in data and data[arr_name].shape == self.arrays[arr_name].shape:
                    self.arrays[arr_name][...] = data[arr_name]

    def set_metrics(self, arr_name: str, coords: dict[str, Any], values: dict[str, float]) -> None:
        """Write a dictionary of scalar metrics at the given axis coordinates."""
        ax_names, _, _ = self.arrays_spec[arr_name]
        idx = tuple(self.axis_index[a][coords[a]] for a in ax_names)
        arr = self.arrays[arr_name]
        m_idx = self.metric_index[arr_name]
        for k, v in values.items():
            if k in m_idx and v is not None:
                arr[idx + (m_idx[k],)] = float(v)

    def mark_done(self, run_key: str) -> None:
        self.done_runs.add(run_key)

    def is_done(self, run_key: str) -> bool:
        return run_key in self.done_runs

    def save(self) -> None:
        """Atomically persist compressed .npz and compact meta.json."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tmp_npz = self.out_dir / f".{self.prefix}_data.tmp.npz"
        np.savez_compressed(tmp_npz, **self.arrays)
        os.replace(tmp_npz, self.npz_path)

        meta = {
            "schema": "structured_npz_v1",
            "prefix": self.prefix,
            "axes": self.axes,
            "arrays": {
                name: {
                    "axes": ax_names,
                    "metrics": metric_names,
                    "shape": list(self.arrays[name].shape),
                    "dtype": str(self.arrays[name].dtype),
                }
                for name, (ax_names, metric_names, _) in self.arrays_spec.items()
            },
            "done_runs": sorted(self.done_runs),
            **self.extra_meta,
        }
        tmp_meta = self.out_dir / f".{self.prefix}_meta.tmp.json"
        tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_meta, self.meta_path)


def merge_shards(shard_meta_paths: list[str | Path], out_dir: str | Path, out_prefix: str) -> Path:
    """Merge multiple shard .npz + meta.json files (same tensor grid) into one unified .npz + meta.json."""
    if not shard_meta_paths:
        raise ValueError("No shard meta paths provided")

    first_meta_path = Path(shard_meta_paths[0])
    base_meta = json.loads(first_meta_path.read_text(encoding="utf-8"))
    merged_done: set[str] = set()
    merged_arrays: dict[str, np.ndarray] = {}

    for mp in shard_meta_paths:
        mp = Path(mp)
        m = json.loads(mp.read_text(encoding="utf-8"))
        merged_done.update(m.get("done_runs", []))
        npz_p = mp.parent / f"{m['prefix']}_data.npz"
        with np.load(npz_p, allow_pickle=False) as data:
            for k in data.files:
                arr = data[k]
                if k not in merged_arrays:
                    merged_arrays[k] = arr.copy()
                else:
                    mask = ~np.isnan(arr)
                    merged_arrays[k][mask] = arr[mask]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out_npz = out_path / f"{out_prefix}_data.npz"
    out_meta = out_path / f"{out_prefix}_meta.json"
    np.savez_compressed(out_npz, **merged_arrays)

    base_meta["prefix"] = out_prefix
    base_meta["done_runs"] = sorted(merged_done)
    base_meta["merged_from"] = [str(p) for p in shard_meta_paths]
    out_meta.write_text(json.dumps(base_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_npz


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        axes = {"arch": ["FNN", "CNN"], "epoch": [0, 1, 2]}
        spec = {"curves": (["arch", "epoch"], ["train_ce", "test_ce", "train_acc", "test_acc"], "float32")}
        s0 = StructuredNPZStore(td, "test_s0", axes, spec)
        s0.set_metrics("curves", {"arch": "FNN", "epoch": 0}, {"train_ce": 2.3, "test_ce": 2.31, "train_acc": 0.1, "test_acc": 0.1})
        s0.mark_done("FNN")
        s0.save()

        # Verify exact resume reload
        s0_reload = StructuredNPZStore(td, "test_s0", axes, spec)
        assert s0_reload.is_done("FNN")
        assert abs(float(s0_reload.arrays["curves"][0, 0, 0]) - 2.3) < 1e-5

        # Verify shard merge
        s1 = StructuredNPZStore(td, "test_s1", axes, spec)
        s1.set_metrics("curves", {"arch": "CNN", "epoch": 2}, {"train_ce": 0.5, "test_ce": 0.8, "train_acc": 0.85, "test_acc": 0.72})
        s1.mark_done("CNN")
        s1.save()

        merged = merge_shards([Path(td) / "test_s0_meta.json", Path(td) / "test_s1_meta.json"], td, "test_merged")
        with np.load(merged) as d:
            assert abs(float(d["curves"][0, 0, 0]) - 2.3) < 1e-5
            assert abs(float(d["curves"][1, 2, 3]) - 0.72) < 1e-5
            assert np.isnan(d["curves"][1, 0, 0])
        print("StructuredNPZStore self-test PASS (save, resume, shard-merge verified)")
