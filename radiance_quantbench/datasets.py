"""Bundled dataset loaders and SHA-256 integrity verification for Radiance QuantBench."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from typing import Any, Dict, List, Optional

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent
BUNDLED_DATA_DIR = PACKAGE_ROOT / "data"


def resolve_data_dir(data_dir: Optional[str | pathlib.Path] = None) -> pathlib.Path:
    """Resolve dataset directory from explicit arg, env var, or bundled package data."""
    if data_dir:
        return pathlib.Path(data_dir).expanduser().resolve()
    env_dir = os.environ.get("RADIANCE_QUANTBENCH_DATA_DIR", "").strip()
    if env_dir:
        return pathlib.Path(env_dir).expanduser().resolve()
    return BUNDLED_DATA_DIR


def _read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"QuantBench dataset file not found: {path}. "
            "Pass --data-dir or set RADIANCE_QUANTBENCH_DATA_DIR if using custom datasets."
        )
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def verify_data_manifest(data_dir: Optional[str | pathlib.Path] = None) -> Dict[str, Any]:
    """Verify SHA-256 checksums and row counts of bundled datasets against manifest.json."""
    root = resolve_data_dir(data_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, spec in (manifest.get("files") or {}).items():
        fpath = root / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Manifest dataset missing: {fpath}")
        raw = fpath.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {fname}: expected {spec['sha256']}, got {digest}"
            )
        n_rows = sum(1 for ln in raw.decode("utf-8").splitlines() if ln.strip())
        if n_rows != int(spec["rows"]):
            raise ValueError(
                f"Row count mismatch for {fname}: expected {spec['rows']}, got {n_rows}"
            )
    return manifest


def load_bfcl_dataset(
    bfcl_split: str = "simple",
    data_dir: Optional[str | pathlib.Path] = None,
) -> List[Dict[str, Any]]:
    root = resolve_data_dir(data_dir)
    fname = "bfcl_400_mixed.jsonl" if bfcl_split == "mixed" else "bfcl_400.jsonl"
    rows = _read_jsonl(root / fname)
    for r in rows:
        r["_id"] = str(r["id"])
    return rows


def load_bcb_hard_dataset(
    data_dir: Optional[str | pathlib.Path] = None,
) -> List[Dict[str, Any]]:
    root = resolve_data_dir(data_dir)
    rows = _read_jsonl(root / "bigcodebench_hard_148.jsonl")
    for r in rows:
        r["_id"] = str(r["task_id"])
    return rows


def load_aime_dataset(
    data_dir: Optional[str | pathlib.Path] = None,
) -> List[Dict[str, Any]]:
    root = resolve_data_dir(data_dir)
    rows = _read_jsonl(root / "aime_2024_2025_60.jsonl")
    for r in rows:
        r["_id"] = str(r["id"])
    return rows


def load_ifbench_dataset(
    data_dir: Optional[str | pathlib.Path] = None,
    path: Optional[pathlib.Path] = None,
) -> List[Dict[str, Any]]:
    if path is not None:
        target = pathlib.Path(path)
    else:
        target = resolve_data_dir(data_dir) / "IFBench_test.jsonl"
    rows = _read_jsonl(target)
    for r in rows:
        r["_id"] = str(r["key"])
    return rows
