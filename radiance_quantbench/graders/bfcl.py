"""Exact BFCL OpenAI tool schema converter and AST function-call grader."""

from __future__ import annotations

import ast
import copy
import json
import math
import re
from typing import Any, Dict, List, Tuple

_BFCL_TYPE_MAP = {
    "dict": "object",
    "float": "number",
    "integer": "integer",
    "int": "integer",
    "string": "string",
    "str": "string",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "list": "array",
    "tuple": "array",
    "object": "object",
    "number": "number",
}


def _convert_bfcl_schema(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema
    out = copy.deepcopy(schema)
    t = out.get("type")
    if isinstance(t, str):
        lo = t.lower()
        if lo == "any":
            out.pop("type", None)
        else:
            out["type"] = _BFCL_TYPE_MAP.get(lo, "string")
    if "properties" in out and isinstance(out["properties"], dict):
        out["properties"] = {k: _convert_bfcl_schema(v) for k, v in out["properties"].items()}
    if "items" in out:
        out["items"] = _convert_bfcl_schema(out["items"])
    # OpenAI JSON Schema expects object properties when type == object
    if out.get("type") == "object" and "properties" not in out:
        out["properties"] = {}
    return out


def bfcl_functions_to_openai_tools(
    funcs: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Convert BFCL function defs to OpenAI `tools=[]` and return `sanitized_name -> orig_name`."""
    tools: List[Dict[str, Any]] = []
    name_map: Dict[str, str] = {}
    for fn in funcs:
        orig_name = str(fn["name"])
        # OpenAI tool names match ^[a-zA-Z0-9_-]{1,64}$; replace dots cleanly and map back at grade time
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "__", orig_name)[:64]
        name_map[safe_name] = orig_name
        name_map[orig_name] = orig_name
        params = _convert_bfcl_schema(fn.get("parameters") or {"type": "object", "properties": {}})
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": safe_name,
                    "description": str(fn.get("description") or ""),
                    "parameters": params,
                },
            }
        )
    return tools, name_map


def _norm_bfcl_str(s: str) -> str:
    # Official BFCL string standardization: strip whitespace, lowercase, remove punctuation/spaces
    return re.sub(r"[\s,./\-_^]+", "", s.strip().lower())


def _bfcl_val_matches(pred: Any, allowed: Any) -> bool:
    if pred is None and allowed in ("", None):
        return True
    if isinstance(allowed, bool):
        if isinstance(pred, bool):
            return pred is allowed
        if isinstance(pred, str):
            return pred.strip().lower() == str(allowed).lower()
        return False
    if isinstance(allowed, (int, float)) and not isinstance(allowed, bool):
        if isinstance(pred, (int, float)) and not isinstance(pred, bool):
            return math.isclose(float(pred), float(allowed), rel_tol=1e-4, abs_tol=1e-4)
        if isinstance(pred, str):
            try:
                return math.isclose(float(pred.strip()), float(allowed), rel_tol=1e-4, abs_tol=1e-4)
            except Exception:
                return False
        return False
    if isinstance(allowed, str):
        if not isinstance(pred, str):
            return _norm_bfcl_str(str(pred)) == _norm_bfcl_str(allowed)
        return _norm_bfcl_str(pred) == _norm_bfcl_str(allowed)
    if isinstance(allowed, (list, tuple)):
        if not isinstance(pred, (list, tuple)) or len(pred) != len(allowed):
            return False
        return all(_bfcl_val_matches(p, a) for p, a in zip(pred, allowed))
    if isinstance(allowed, dict):
        if not isinstance(pred, dict) or set(pred.keys()) != set(allowed.keys()):
            return False
        return all(_bfcl_val_matches(pred[k], allowed[k]) for k in allowed)
    return pred == allowed


def _parse_fallback_tool_calls(content: str) -> List[Tuple[str, Dict[str, Any]]]:
    calls: List[Tuple[str, Dict[str, Any]]] = []
    if not content:
        return calls
    # 1. Qwen/Hermes <tool_call>{...}</tool_call>
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, flags=re.S):
        try:
            obj = json.loads(m.group(1))
            name = obj.get("name")
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if name and isinstance(args, dict):
                calls.append((str(name), args))
        except Exception:
            pass
    if calls:
        return calls
    # 2. Python-style `[func(a=1, b="x")]` fallback
    txt = content.strip()
    m = re.search(r"\[([a-zA-Z0-9_.]+\(.*\))\]", txt, flags=re.S)
    expr = f"[{m.group(1)}]" if m else txt
    try:
        tree = ast.parse(expr, mode="eval")
        nodes = tree.body.elts if isinstance(tree.body, ast.List) else [tree.body]
        for node in nodes:
            if isinstance(node, ast.Call):
                fn_name = ast.unparse(node.func)
                kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg is not None}
                calls.append((fn_name, kw))
    except Exception:
        pass
    return calls


def extract_bfcl_calls(
    resp: Dict[str, Any],
    name_map: Dict[str, str],
) -> List[Tuple[str, Dict[str, Any]]]:
    calls: List[Tuple[str, Dict[str, Any]]] = []
    for tc in resp.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_name = str(fn.get("name") or "")
        orig_name = name_map.get(raw_name, raw_name)
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                return []
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if orig_name:
            calls.append((orig_name, args))
    if not calls:
        for raw_name, args in _parse_fallback_tool_calls(resp.get("content") or ""):
            calls.append((name_map.get(raw_name, raw_name), args))
    return calls


def _match_single_bfcl_call(
    pred_name: str,
    pred_args: Dict[str, Any],
    gt_entry: Dict[str, Dict[str, List[Any]]],
) -> bool:
    if len(gt_entry) != 1:
        return False
    gt_name, gt_params = next(iter(gt_entry.items()))
    if pred_name != gt_name and pred_name.replace("__", ".") != gt_name:
        return False
    # No unexpected extra keys outside ground-truth parameter spec
    for k in pred_args:
        if k not in gt_params:
            return False
    for k, allowed_vals in gt_params.items():
        if k not in pred_args:
            if "" in allowed_vals or None in allowed_vals:
                continue
            return False
        if not any(_bfcl_val_matches(pred_args[k], a) for a in allowed_vals):
            return False
    return True


def grade_bfcl_item(
    calls: List[Tuple[str, Dict[str, Any]]],
    ground_truth: List[Dict[str, Any]],
) -> bool:
    """Exact BFCL AST grader supporting single, multiple, parallel, and parallel-multiple calls."""
    if not ground_truth:
        return len(calls) == 0
    if len(calls) != len(ground_truth):
        return False
    # Order-independent bipartite matching for parallel calls (N is small, typically 1..6)
    used = [False] * len(calls)

    def backtrack(gt_idx: int) -> bool:
        if gt_idx == len(ground_truth):
            return True
        gt_entry = ground_truth[gt_idx]
        for ci, (cname, cargs) in enumerate(calls):
            if not used[ci] and _match_single_bfcl_call(cname, cargs, gt_entry):
                used[ci] = True
                if backtrack(gt_idx + 1):
                    return True
                used[ci] = False
        return False

    return backtrack(0)
