"""Deterministic verifier bridge for the vendored official allenai/IFBench evaluator."""

from __future__ import annotations

import os
import pathlib
import sys
from typing import Any, Dict, List, Optional

VENDOR_IFBENCH_DIR = pathlib.Path(__file__).resolve().parent.parent / "vendor" / "IFBench"


def _resolve_nltk_path() -> Optional[str]:
    env_nd = os.environ.get("NLTK_DATA", "").strip()
    if env_nd and pathlib.Path(env_nd).is_dir():
        return env_nd
    for cand in (
        pathlib.Path("/usr/local/share/nltk_data"),
        pathlib.Path("/usr/share/nltk_data"),
        pathlib.Path.home() / "nltk_data",
    ):
        if cand.is_dir():
            return str(cand)
    return None


def _import_ifbench_eval() -> Any:
    if not VENDOR_IFBENCH_DIR.is_dir():
        raise FileNotFoundError(
            f"Vendored allenai/IFBench directory missing: {VENDOR_IFBENCH_DIR}"
        )
    if str(VENDOR_IFBENCH_DIR) not in sys.path:
        sys.path.insert(0, str(VENDOR_IFBENCH_DIR))

    nltk_dir = _resolve_nltk_path()
    try:
        import nltk

        if nltk_dir and nltk_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_dir)
        import evaluation_lib as ifb_eval
    except ImportError as exc:
        raise RuntimeError(
            "IFBench verifier dependencies are missing. Install `radiance-quantbench` "
            "(requires absl-py, emoji, immutabledict, langdetect, nltk, syllapy) "
            "or run via the prebuilt Docker image."
        ) from exc
    return ifb_eval


def grade_ifbench_batch(
    rows: List[Dict[str, Any]],
    responses_by_id: Dict[str, str],
) -> Dict[str, Dict[str, Any]]:
    """Grade IFBench items with the exact official allenai/IFBench verifier.

    Returns `{item_id: {"strict_pass", "loose_pass", "n_instructions",
    "n_strict_followed", "n_loose_followed", "strict_list", "loose_list"}}`.
    """
    if not rows:
        return {}

    ifb_eval = _import_ifbench_eval()
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        iid = str(r["_id"])
        resp = str(responses_by_id.get(iid, "") or "")
        inp_s = ifb_eval.InputExample(
            key=r["key"],
            instruction_id_list=list(r["instruction_id_list"]),
            prompt=r["prompt"],
            kwargs=[dict(k) for k in r["kwargs"]],
        )
        inp_l = ifb_eval.InputExample(
            key=r["key"],
            instruction_id_list=list(r["instruction_id_list"]),
            prompt=r["prompt"],
            kwargs=[{k: v for k, v in kw.items() if v is not None} for kw in r["kwargs"]],
        )
        p2r = {r["prompt"]: resp}
        res_s = ifb_eval.test_instruction_following_strict(inp_s, p2r)
        res_l = ifb_eval.test_instruction_following_loose(inp_l, p2r)
        out[iid] = {
            "strict_pass": bool(res_s.follow_all_instructions),
            "loose_pass": bool(res_l.follow_all_instructions),
            "n_instructions": len(r["instruction_id_list"]),
            "n_strict_followed": sum(1 for x in res_s.follow_instruction_list if x),
            "n_loose_followed": sum(1 for x in res_l.follow_instruction_list if x),
            "strict_list": [bool(x) for x in res_s.follow_instruction_list],
            "loose_list": [bool(x) for x in res_l.follow_instruction_list],
        }
    return out
