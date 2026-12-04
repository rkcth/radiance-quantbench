"""Standalone Radiance QuantBench runner — Quantization Discrimination Suite.

Reusable, resumable, streaming-enabled evaluation harness designed to expose subtle
real-world quality, long-context, and throughput differences across quantization
formats and recipes (IQR, EXL3, FP8, mixed-precision) on native Radiance endpoints.

Presets:
  - full  (default) — All 7 pillars (telemetry + 932 scored items + 16 prose prompts).
  - core            — Telemetry + 5 scored pillars (932 items, skips prose).
  - quick           — Fast screening slice (~268 scored items across all 5 scored
                      pillars: BFCL 100, BCB-Hard 40, AIME 20, IFBench 100, RULER 8).

Wall-clock runtime scales with model decode speed (tok/s), reasoning effort (high-effort
reasoning models generate multi-thousand-token traces on AIME and BigCodeBench-Hard),
and request concurrency (--conc).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import pathlib
import random
import re
import statistics
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from . import __version__
from .datasets import (
    load_aime_dataset,
    load_bcb_hard_dataset,
    load_bfcl_dataset,
    load_ifbench_dataset,
    resolve_data_dir,
    verify_data_manifest,
)
from .graders.aime import grade_aime_item
from .graders.bcb_hard import extract_bcb_code, grade_bcb_hard_item
from .graders.bfcl import (
    bfcl_functions_to_openai_tools,
    extract_bfcl_calls,
    grade_bfcl_item,
)
from .graders.ifbench import grade_ifbench_batch

DEFAULT_OUT_ROOT = pathlib.Path("qb-runs")

PILLAR_ORDER = [
    "telemetry",
    "bfcl",
    "bcb_hard",
    "aime",
    "ifbench",
    "ruler",
    "prose",
]

CORE_PILLARS = [
    "telemetry",
    "bfcl",
    "bcb_hard",
    "aime",
    "ifbench",
    "ruler",
]

SCORED_PILLARS = ["bfcl", "bcb_hard", "aime", "ifbench", "ruler"]

QUICK_PILLAR_LIMITS: Dict[str, int] = {
    "bfcl": 100,
    "bcb_hard": 40,
    "aime": 20,
    "ifbench": 100,
    "ruler": 8,
    "prose": 8,
}

PILLAR_META: Dict[str, Dict[str, Any]] = {
    "telemetry": {"label": "Telemetry & Speed", "expected_n": 8, "default_max_tokens": 512},
    "bfcl": {"label": "BFCL (Tools)", "expected_n": 400, "default_max_tokens": 16384},
    "bcb_hard": {"label": "BigCodeBench-Hard", "expected_n": 148, "default_max_tokens": 16384},
    "aime": {"label": "AIME 2024+2025", "expected_n": 60, "default_max_tokens": 16384},
    "ifbench": {"label": "IFBench (OOD)", "expected_n": 300, "default_max_tokens": 8192},
    "ruler": {"label": "RULER Long-Ctx", "expected_n": 24, "default_max_tokens": 2048},
    "prose": {"label": "Prose Suite", "expected_n": 16, "default_max_tokens": 4096},
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")


# ---------------------------------------------------------------------------
# URL, Auth, Payload & Checkpoint Helpers (Zero Secrets Logged)
# ---------------------------------------------------------------------------

def normalize_base_url(base_url: str) -> str:
    """Normalize endpoint URL; auto-append /v1 if no path component was supplied."""
    raw = (base_url or "http://127.0.0.1:8000/v1").strip().rstrip("/")
    parsed = urllib.parse.urlparse(raw)
    if not parsed.path or parsed.path == "/":
        return raw + "/v1"
    return raw


def resolve_api_key(cli_key: Optional[str], key_file: Optional[str]) -> str:
    if cli_key:
        return cli_key.strip()
    env_k = os.environ.get("RADIANCE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if env_k.strip():
        return env_k.strip()
    if key_file:
        p = pathlib.Path(key_file).expanduser()
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    return ""


def parse_control_vector_arg(spec: str) -> Any:
    s = (spec or "omit").strip()
    lo = s.lower()
    if lo in ("omit", "none", "server", ""):
        return None
    if lo in ("off", "false", "0"):
        return False
    if lo in ("on", "true", "1"):
        return True
    if "," in s:
        return [tok.strip() for tok in s.split(",") if tok.strip()]
    return s


def discover_model(base_url: str, api_key: str, timeout: float = 15.0) -> str:
    url = normalize_base_url(base_url).rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ids = [m["id"] for m in data.get("data", []) if m.get("id")]
    if not ids:
        raise RuntimeError(f"No models returned by {url}")
    return ids[0]


def build_ttc_headers(
    *,
    ttc_n: int = 0,
    ttc_mode: str = "",
    ttc_elastic: str = "",
    ttc_early_cancel: str = "",
    control_vector_str: str = "",
) -> Dict[str, str]:
    hdrs: Dict[str, str] = {}
    cv = (control_vector_str or "").strip()
    if cv and cv.lower() not in ("off", "false", "0", "none", "omit", "server"):
        hdrs["X-Control-Vector"] = cv
    if ttc_n and int(ttc_n) > 0:
        hdrs["X-TTC-N"] = str(int(ttc_n))
    if ttc_mode and ttc_mode.strip():
        hdrs["X-TTC-Mode"] = ttc_mode.strip()
    if ttc_elastic and ttc_elastic.strip():
        hdrs["X-TTC-Elastic"] = ttc_elastic.strip().lower()
    if ttc_early_cancel and ttc_early_cancel.strip():
        hdrs["X-TTC-Early-Cancel"] = ttc_early_cancel.strip().lower()
    return hdrs


def build_chat_payload(
    *,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    temperature: float,
    seed: int,
    control_vector: Any,
    reasoning_effort: str,
    tools: Optional[List[Dict[str, Any]]] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "seed": int(seed),
        "stream": False,
    }
    if top_p is not None:
        payload["top_p"] = float(top_p)
    if top_k is not None:
        payload["top_k"] = int(top_k)
    if control_vector is not None:
        payload["control_vector"] = control_vector

    eff = (reasoning_effort or "default").strip().lower()
    if eff == "none":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif eff in ("low", "medium", "high", "xhigh"):
        payload["reasoning_effort"] = eff
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": eff}
    elif eff != "default":
        payload["reasoning_effort"] = eff

    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    return payload


def parse_chat_response(raw: Dict[str, Any]) -> Dict[str, Any]:
    choice = (raw.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not reasoning and "<think>" in content and "</think>" in content:
        m = re.search(r"<think>(.*?)</think>\s*(.*)", content, flags=re.S)
        if m:
            reasoning = m.group(1)
            content = m.group(2)
    usage = raw.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason") or "",
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }


def load_checkpoint(
    jsonl_path: pathlib.Path,
    retry_errors: bool = False,
) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            item_id = str(rec.get("id", ""))
            if not item_id:
                continue
            if retry_errors and not rec.get("ok", False):
                continue
            done[item_id] = rec
    return done


# ---------------------------------------------------------------------------
# Context-Target Parsing & Health / Repetition Loop Detectors
# ---------------------------------------------------------------------------

def parse_ctx_size(token_str: str) -> int:
    """Parse human context sizes like '32k', '128K', '256k', '131072' -> integer tokens."""
    s = (token_str or "").strip().lower().replace("_", "").replace(",", "")
    if not s:
        raise ValueError("Empty context target")
    if s.endswith("k"):
        val = float(s[:-1])
        return int(round(val * 1024))
    if s.endswith("m"):
        val = float(s[:-1])
        return int(round(val * 1024 * 1024))
    return int(s)


def format_ctx_label(tokens: int) -> str:
    if tokens >= 1024 and tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    if tokens >= 1000 and tokens % 1000 == 0:
        return f"{tokens // 1000}K"
    return f"{round(tokens / 1024)}K"


def resolve_ruler_tiers(context_targets: str, model_max_ctx: int) -> List[int]:
    """Compute canonical RULER context tiers: 32K, 64K, 128K, and min(model_max_ctx, 256K).

    Also respects custom `--context-targets` (e.g. `128k,256k` or `32k,64k,128k,256k`).
    Always caps every tier at `model_max_ctx` and deduplicates in ascending order.
    """
    cap = max(8192, int(model_max_ctx))
    requested = [parse_ctx_size(x) for x in (context_targets or "128k,256k").split(",") if x.strip()]
    base_tiers = [32 * 1024, 64 * 1024, 128 * 1024]
    ext_candidates = [min(cap, t) for t in requested]
    if not ext_candidates:
        ext_candidates = [min(cap, 256 * 1024)]
    tiers = sorted({min(cap, t) for t in (base_tiers + ext_candidates) if t >= 8192})
    return tiers


def detect_repetition_loop(text: str, finish_reason: str = "") -> Tuple[bool, str]:
    """Deterministically detect runaway repetition loops common in low-bit quants.

    Catches:
      1. Consecutive repeated lines (>= 6 identical non-trivial lines).
      2. High tail n-gram repetition (last 240 words have < 25% unique 6-grams).
      3. Any 48-char chunk repeated >= 6 times in the last 8000 chars.
      4. Length-truncated degenerate tail.
    """
    t = (text or "").strip()
    if not t:
        return False, ""

    lines = [ln.strip() for ln in t.splitlines() if len(ln.strip()) >= 16]
    if len(lines) >= 6:
        run = 1
        for i in range(1, len(lines)):
            if lines[i] == lines[i - 1]:
                run += 1
                if run >= 6:
                    return True, f"repeated_line_x{run}"
            else:
                run = 1

    words = re.findall(r"\S+", t)
    if len(words) >= 120:
        tail = words[-240:]
        n = 6
        if len(tail) >= n * 4:
            ngrams = [tuple(tail[i : i + n]) for i in range(len(tail) - n + 1)]
            uniq_ratio = len(set(ngrams)) / max(1, len(ngrams))
            if uniq_ratio < 0.25:
                return True, f"tail_6gram_uniq={uniq_ratio:.2f}"

    sample = t[-8000:]
    if len(sample) >= 480:
        counts: Dict[str, int] = {}
        for i in range(0, len(sample) - 48, 24):
            chunk = sample[i : i + 48]
            if len(set(chunk)) <= 3:
                continue
            c = counts.get(chunk, 0) + 1
            counts[chunk] = c
            if c >= 6:
                return True, f"chunk_repeat_x{c}"

    if finish_reason == "length" and len(words) >= 60:
        tail40 = words[-60:]
        if len(set(tail40)) / len(tail40) < 0.22:
            return True, "length_trunc_low_vocab"

    return False, ""


def compute_lexical_diversity(text: str) -> Dict[str, float]:
    """Compute distinct-2 and distinct-3 n-gram ratios for prose quality telemetry."""
    toks = re.findall(r"[a-zA-Z0-9']+", (text or "").lower())
    n_tok = len(toks)
    if n_tok < 4:
        return {"word_count": float(n_tok), "distinct_2": 0.0, "distinct_3": 0.0}
    bg = [tuple(toks[i : i + 2]) for i in range(n_tok - 1)]
    tg = [tuple(toks[i : i + 3]) for i in range(n_tok - 2)]
    return {
        "word_count": float(n_tok),
        "distinct_2": round(len(set(bg)) / max(1, len(bg)), 4),
        "distinct_3": round(len(set(tg)) / max(1, len(tg)), 4),
    }


# ---------------------------------------------------------------------------
# Streaming SSE & Non-Streaming OpenAI-Compatible Client
# ---------------------------------------------------------------------------

def _split_inline_think(content: str, reasoning: str) -> Tuple[str, str]:
    if not reasoning and "<think>" in content and "</think>" in content:
        m = re.search(r"<think>(.*?)</think>\s*(.*)", content, flags=re.S)
        if m:
            return m.group(2), m.group(1)
    if not reasoning and "<think>" in content and "</think>" not in content:
        idx = content.find("<think>")
        return content[:idx].strip(), content[idx + len("<think>") :]
    return content, reasoning


def parse_sse_lines(
    lines_iter: Any,
    t0: float,
    x_ttc: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Assemble OpenAI-compatible SSE stream lines into a normalized parsed response + timing."""
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tc_acc: Dict[int, Dict[str, Any]] = {}
    finish_reason = ""
    usage: Dict[str, Any] = {}
    first_tok_t: Optional[float] = None
    chunk_tokens = 0

    for raw_line in lines_iter:
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace").strip()
        else:
            line = str(raw_line).strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            evt = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        if isinstance(evt.get("usage"), dict) and evt["usage"]:
            usage = evt["usage"]

        choices = evt.get("choices") or []
        if not choices:
            continue
        ch = choices[0]
        if ch.get("finish_reason"):
            finish_reason = str(ch["finish_reason"])
        delta = ch.get("delta") or {}

        c_piece = delta.get("content")
        r_piece = delta.get("reasoning_content")
        if r_piece is None:
            r_piece = delta.get("reasoning")
        tc_pieces = delta.get("tool_calls") or []

        got_tok = False
        if c_piece:
            content_parts.append(str(c_piece))
            got_tok = True
        if r_piece:
            reasoning_parts.append(str(r_piece))
            got_tok = True
        if tc_pieces:
            got_tok = True
            for tc in tc_pieces:
                idx = int(tc.get("index", 0))
                slot = tc_acc.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                if tc.get("type"):
                    slot["type"] = str(tc["type"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])

        if got_tok:
            chunk_tokens += 1
            if first_tok_t is None:
                first_tok_t = time.monotonic()

    t_end = time.monotonic()
    total_s = max(1e-6, t_end - t0)
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else total_s
    decode_s = max(1e-6, t_end - first_tok_t) if first_tok_t is not None else total_s

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    content, reasoning = _split_inline_think(content, reasoning)
    tool_calls = [tc_acc[k] for k in sorted(tc_acc.keys())]

    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    if comp_toks == 0 and chunk_tokens > 0:
        comp_toks = chunk_tokens
    total_toks = int(usage.get("total_tokens") or (prompt_toks + comp_toks))
    decode_tok_s = (comp_toks / decode_s) if comp_toks > 1 else (comp_toks / total_s if comp_toks else 0.0)

    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": total_toks,
        "ttft_s": round(ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "latency_s": round(total_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "_x_ttc": x_ttc or {},
    }


def post_chat_completion(
    base_url: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout: float = 600.0,
    retries: int = 3,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    url = normalize_base_url(base_url).rstrip("/") + "/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    last_err = ""
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                data["_x_ttc"] = {
                    k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-ttc")
                }
                return data
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            last_err = f"HTTP {exc.code}: {err_body}"
            if exc.code in (400, 401, 403, 404, 422):
                raise RuntimeError(last_err) from exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            last_err = f"transport error: {exc}"
        if attempt + 1 < retries:
            time.sleep(min(2.0 * (attempt + 1), 8.0))
    raise RuntimeError(last_err or "unknown request error")


def post_chat_completion_stream(
    base_url: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout: float = 600.0,
    retries: int = 3,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """POST /chat/completions with SSE streaming enabled for exact TTFT & live decode tok/s."""
    url = normalize_base_url(base_url).rstrip("/") + "/chat/completions"
    req_payload = dict(payload)
    req_payload["stream"] = True
    req_payload["stream_options"] = {"include_usage": True}
    body = json.dumps(req_payload).encode("utf-8")

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    last_err = ""
    for attempt in range(retries):
        t0 = time.monotonic()
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                x_ttc = {
                    k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-ttc")
                }
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "application/json" in ctype:
                    raw = json.loads(resp.read().decode("utf-8"))
                    parsed = parse_chat_response(raw)
                    t_end = time.monotonic()
                    dt = max(1e-6, t_end - t0)
                    ct = parsed["completion_tokens"]
                    parsed["content"], parsed["reasoning"] = _split_inline_think(
                        parsed["content"], parsed["reasoning"]
                    )
                    parsed.update(
                        ttft_s=round(dt, 4),
                        decode_s=round(dt, 4),
                        latency_s=round(dt, 4),
                        decode_tok_s=round(ct / dt, 2) if ct else 0.0,
                        _x_ttc=x_ttc,
                    )
                    return parsed
                return parse_sse_lines(resp, t0=t0, x_ttc=x_ttc)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            last_err = f"HTTP {exc.code}: {err_body}"
            if exc.code in (400, 401, 403, 404, 422):
                raise RuntimeError(last_err) from exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            last_err = f"transport error: {exc}"
        if attempt + 1 < retries:
            time.sleep(min(2.0 * (attempt + 1), 8.0))
    raise RuntimeError(last_err or "unknown stream request error")


def execute_chat(
    *,
    base_url: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout: float,
    stream: bool,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run a chat completion via SSE stream (default) or standard JSON POST."""
    if stream:
        return post_chat_completion_stream(
            base_url, api_key, payload, timeout=timeout, extra_headers=extra_headers
        )
    t0 = time.monotonic()
    raw = post_chat_completion(
        base_url, api_key, payload, timeout=timeout, extra_headers=extra_headers
    )
    dt = max(1e-6, time.monotonic() - t0)
    parsed = parse_chat_response(raw)
    parsed["content"], parsed["reasoning"] = _split_inline_think(
        parsed["content"], parsed["reasoning"]
    )
    ct = parsed["completion_tokens"]
    parsed.update(
        ttft_s=round(dt, 4),
        decode_s=round(dt, 4),
        latency_s=round(dt, 4),
        decode_tok_s=round(ct / dt, 2) if ct else 0.0,
        _x_ttc=raw.get("_x_ttc") or {},
    )
    return parsed


def scrape_server_metrics(
    base_url: str,
    api_key: str,
    metrics_url: str = "",
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Best-effort scrape of Radiance Prometheus /metrics endpoint for VRAM / KV telemetry."""
    if metrics_url:
        url = metrics_url
    else:
        u = urllib.parse.urlparse(normalize_base_url(base_url))
        url = f"{u.scheme}://{u.netloc}/metrics"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return {"available": False, "url": url, "error": str(exc)[:160]}

    parsed_metrics: Dict[str, float] = {}
    interesting = ("vram", "gpu_mem", "kv_cache", "memory_bytes", "tok_s", "tokens", "requests", "cache_hit")
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key, val_s = parts[0], parts[1]
        lo = key.lower()
        if any(tag in lo for tag in interesting):
            try:
                parsed_metrics[key] = float(val_s)
            except ValueError:
                pass
    return {"available": True, "url": url, "metrics": parsed_metrics}


# ---------------------------------------------------------------------------
# Pillar 6: Deterministic 24-Probe RULER Suite (Multi-Needle + Multi-Hop VT)
# ---------------------------------------------------------------------------

_RULER_HAYSTACK_TOPICS = [
    "Subsea fiber-optic repeaters amplify optical carriers every sixty kilometers using erbium-doped segments pumped by redundant laser diodes. Fault-localization consoles compare optical time-domain reflectometry traces against seasonal seafloor temperature profiles before dispatching cable-repair vessels.",
    "Geodetic leveling networks combine dual-frequency satellite baselines with spirit-level benchmarks anchored into exposed granite bedrock. Post-glacial rebound tilts northern lake basins by several millimeters per year, requiring periodic updates to harbor datum tables.",
    "High-voltage direct-current converter stations pair modular multilevel bridges with harmonic filter banks to interconnect asynchronous regional grids. Valve-hall cooling loops circulate deionized water through heat exchangers rated for continuous full-load operation.",
    "Stratospheric balloon payloads carry infrared Fourier-transform spectrometers above ninety-nine percent of atmospheric water vapor. Telemetry ground stations track azimuth elevation angles across three-hundred-kilometer horizons while logging battery bus temperatures.",
    "Precision horology workshops balance bimetallic compensation wheels inside vacuum chambers to isolate barometric amplitude shifts. Microscopic jewel bearings reduce pivot friction so mechanical marine chronometers hold sub-second daily rates over multi-month voyages.",
    "Estuarine sediment cores preserve alternating silt and diatom laminae that record historical storm surges and watershed land-use transitions. Radiocarbon calibration curves align organic macrofossils with regional tephra marker beds.",
    "Cryogenic air-separation columns distill liquefied nitrogen, oxygen, and argon across structured aluminum packing trays operating below minus one hundred eighty degrees Celsius. Reversing heat exchangers freeze out trace moisture and carbon dioxide prior to main-column entry.",
    "Railway ballast tamping machines lift and align steel sleepers to millimeter tolerances using optical chord lasers mounted ahead of vibrating tines. Track-geometry cars measure gauge widening and twist defects at revenue operating speeds.",
    "Photogrammetric heritage surveys stitch calibrated medium-format exposures into dense textured meshes without contacting fragile frescoes. Structured-light scanners resolve sub-millimeter chisel marks across vaulted masonry arches.",
    "Autonomous glider fleets profile coastal upwelling filaments by adjusting internal buoyancy bladders between the surface and one thousand meters depth. Satellite iridium bursts transmit salinity, chlorophyll fluorescence, and dissolved oxygen transects after each dive.",
    "Industrial induction furnaces melt recycled stainless alloys inside refractory crucibles lined with rammed alumina-magnesia blends. Optical pyrometers and immersion thermocouples verify tapping temperatures before continuous casting into billet molds.",
    "Long-span suspension bridges monitor cable-wire acoustic emissions and deck-box vertical accelerations across twenty-four-hour wind cycles. Tuned mass dampers inside steel towers dissipate vortex-induced resonance during gale crossings.",
]

_CODE_PREFIXES = [
    "ALDER", "BASALT", "COBALT", "DRIFT", "EMBER", "FJORD", "GRANITE", "HELIX",
    "INDIGO", "JASPER", "KELVIN", "LATTICE", "MARBLE", "NIMBUS", "ONYX", "PRISM",
    "QUARTZ", "RIDGE", "SOLAR", "TIMBER", "UMBRA", "VORTEX", "WILLOW", "ZENITH",
]

_VAR_POOLS = [
    "ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON", "ZETA", "THETA", "KAPPA",
    "LAMBDA", "SIGMA", "OMEGA", "ORION", "LYRA", "DRACO", "VEGA", "CYGNUS",
    "AURORA", "BOREAL", "CIRRUS", "STRATUS", "TAIGA", "TUNDRA", "MESA", "CANYON",
]


def _build_ruler_haystack_blocks(rng: random.Random, target_chars: int, probe_idx: int) -> List[str]:
    """Generate fast, deterministic, non-repeating haystack paragraphs sized to target_chars."""
    blocks: List[str] = []
    acc = 0
    j = 0
    n_topics = len(_RULER_HAYSTACK_TOPICS)
    while acc < target_chars:
        t1 = _RULER_HAYSTACK_TOPICS[(j + rng.randrange(n_topics)) % n_topics]
        t2 = _RULER_HAYSTACK_TOPICS[(j * 3 + rng.randrange(n_topics)) % n_topics]
        if t2 == t1:
            t2 = _RULER_HAYSTACK_TOPICS[(j + 1) % n_topics]
        yr = 1972 + ((probe_idx * 17 + j * 11) % 54)
        sec = f"R{(probe_idx * 7 + j * 13) % 97:02d}-{100 + ((probe_idx * 31 + j * 29) % 899)}"
        val = 10.5 + ((probe_idx * 19 + j * 41) % 780) * 0.13
        blk = f"[Log {probe_idx:02d}-{j:04d} | {yr} | Sector {sec} | Val {val:.2f}] {t1} {t2}"
        blocks.append(blk)
        acc += len(blk) + 2
        j += 1
    return blocks


def generate_ruler_probes(
    tiers: List[int],
    total_probes: int = 24,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Generate deterministic RULER Multi-Needle + Multi-Hop Variable Tracking probes."""
    if not tiers:
        raise ValueError("tiers must be non-empty")
    n_tiers = len(tiers)
    base_per_tier = total_probes // n_tiers
    rem = total_probes % n_tiers
    counts = [base_per_tier + (1 if i < rem else 0) for i in range(n_tiers)]

    probes: List[Dict[str, Any]] = []
    probe_idx = 0
    for tier_tokens, n_for_tier in zip(tiers, counts):
        tier_label = format_ctx_label(tier_tokens)
        safe_haystack_tokens = int(round(tier_tokens * 0.88))
        target_chars = int(round(safe_haystack_tokens * 4.1))

        for local_i in range(n_for_tier):
            subtask = "mniah" if (local_i % 2 == 0) else "vt"
            sub_rng = random.Random(seed * 1000 + probe_idx * 73 + tier_tokens)
            blocks = _build_ruler_haystack_blocks(sub_rng, target_chars, probe_idx)
            n_blk = len(blocks)

            if subtask == "mniah":
                shift = (local_i // 2) * 0.06
                depths = [
                    min(0.30, 0.10 + shift),
                    min(0.65, 0.48 + shift),
                    min(0.94, 0.82 + shift),
                ]
                p1, p2, p3 = sub_rng.sample(_CODE_PREFIXES, 3)
                v1 = f"{p1}-{sub_rng.randint(1000, 9999)}"
                v2 = f"{sub_rng.randint(210, 890)}.{sub_rng.randint(100, 999)} MHz"
                v3 = f"{p3}-{sub_rng.randint(100, 999)}{sub_rng.choice('ABCDEFGH')}"
                unit_tag = f"UNIT-{probe_idx + 101}"
                needles = [
                    f"CRITICAL RECORD [{unit_tag} / KEY-1]: The primary calibration cipher for {unit_tag} is {v1}.",
                    f"CRITICAL RECORD [{unit_tag} / KEY-2]: The dedicated telemetry carrier for {unit_tag} is {v2}.",
                    f"CRITICAL RECORD [{unit_tag} / KEY-3]: The vault seal token assigned to {unit_tag} is {v3}.",
                ]
                ins_indices = [max(1, min(n_blk - 1, int(round(n_blk * d)))) for d in depths]
                for idx_pos, n_txt in sorted(zip(ins_indices, needles), reverse=True):
                    blocks.insert(idx_pos, n_txt)
                context = "\n\n".join(blocks)
                question = (
                    f"From the archive above, extract all three exact values recorded for {unit_tag}: "
                    "(1) the primary calibration cipher, (2) the dedicated telemetry carrier (including MHz), "
                    "and (3) the vault seal token. List all three exact values clearly."
                )
                gold_parts = [v1, v2, v3]
                probes.append(
                    {
                        "_id": f"ruler_{tier_label.lower()}_mniah_{probe_idx:02d}",
                        "id": f"ruler_{tier_label.lower()}_mniah_{probe_idx:02d}",
                        "subtask": "mniah",
                        "tier_tokens": tier_tokens,
                        "tier_label": tier_label,
                        "depths_pct": [round(d * 100, 1) for d in depths],
                        "approx_tokens": int(round(len(context) / 4.1)),
                        "context_chars": len(context),
                        "context": context,
                        "question": question,
                        "gold_parts": gold_parts,
                        "gold": "|".join(gold_parts),
                    }
                )
            else:
                v_names = sub_rng.sample(_VAR_POOLS, 8)
                chain = [f"{nm}_{probe_idx:02d}" for nm in v_names[:4]]
                dist_a = [f"{nm}_{probe_idx:02d}" for nm in v_names[4:6]]
                dist_b = [f"{nm}_{probe_idx:02d}" for nm in v_names[6:8]]

                target_val = f"{sub_rng.choice(_CODE_PREFIXES)}-{sub_rng.randint(10000, 99999)}"
                dist_val_1 = f"{sub_rng.choice(_CODE_PREFIXES)}-{sub_rng.randint(10000, 99999)}"
                dist_val_2 = f"{sub_rng.choice(_CODE_PREFIXES)}-{sub_rng.randint(10000, 99999)}"
                while dist_val_1 == target_val:
                    dist_val_1 = f"{sub_rng.choice(_CODE_PREFIXES)}-{sub_rng.randint(10000, 99999)}"
                while dist_val_2 in (target_val, dist_val_1):
                    dist_val_2 = f"{sub_rng.choice(_CODE_PREFIXES)}-{sub_rng.randint(10000, 99999)}"

                events = [
                    (0.12, f"VARIABLE ASSIGNMENT: SET {chain[0]} = {target_val}."),
                    (0.22, f"VARIABLE ASSIGNMENT: SET {dist_a[0]} = {dist_val_1}."),
                    (0.36, f"VARIABLE ASSIGNMENT: SET {chain[1]} = {chain[0]}."),
                    (0.51, f"VARIABLE ASSIGNMENT: SET {dist_b[0]} = {dist_val_2}."),
                    (0.62, f"VARIABLE ASSIGNMENT: SET {chain[2]} = {chain[1]}."),
                    (0.74, f"VARIABLE ASSIGNMENT: SET {dist_a[1]} = {dist_a[0]}."),
                    (0.86, f"VARIABLE ASSIGNMENT: SET {chain[3]} = {chain[2]}."),
                    (0.91, f"VARIABLE ASSIGNMENT: SET {dist_b[1]} = {dist_b[0]}."),
                ]
                ins_pairs = [
                    (max(1, min(n_blk - 1, int(round(n_blk * d)))), txt)
                    for d, txt in events
                ]
                for idx_pos, txt in sorted(ins_pairs, reverse=True):
                    blocks.insert(idx_pos, txt)
                context = "\n\n".join(blocks)
                question = (
                    f"Track the VARIABLE ASSIGNMENT statements throughout the archive above. "
                    f"What is the exact final value assigned to variable {chain[3]}? "
                    f"Also state the exact origin variable name at the start of its assignment chain."
                )
                gold_parts = [target_val, chain[0]]
                probes.append(
                    {
                        "_id": f"ruler_{tier_label.lower()}_vt_{probe_idx:02d}",
                        "id": f"ruler_{tier_label.lower()}_vt_{probe_idx:02d}",
                        "subtask": "vt",
                        "tier_tokens": tier_tokens,
                        "tier_label": tier_label,
                        "depths_pct": [12.0, 36.0, 62.0, 86.0],
                        "approx_tokens": int(round(len(context) / 4.1)),
                        "context_chars": len(context),
                        "context": context,
                        "question": question,
                        "gold_parts": gold_parts,
                        "gold": "|".join(gold_parts),
                        "distractors": [dist_val_1, dist_val_2],
                    }
                )
            probe_idx += 1

    return probes


def grade_ruler_item(response: str, probe: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Exact regex/substring verifier for RULER Multi-Needle & Multi-Hop Variable Tracking."""
    resp_norm = re.sub(r"\s+", " ", (response or "")).strip()
    resp_lo = resp_norm.lower()
    gold_parts = [str(p).strip() for p in (probe.get("gold_parts") or []) if str(p).strip()]
    if not gold_parts:
        gold_parts = [p.strip() for p in str(probe.get("gold") or "").split("|") if p.strip()]

    matched: List[str] = []
    missing: List[str] = []
    for part in gold_parts:
        p_lo = part.lower()
        pat = r"(?<![a-z0-9])" + re.escape(p_lo) + r"(?![a-z0-9])"
        if re.search(pat, resp_lo) or p_lo in resp_lo:
            matched.append(part)
        else:
            missing.append(part)

    distractor_hit = False
    if probe.get("subtask") == "vt":
        for dv in probe.get("distractors") or []:
            if str(dv).lower() in resp_lo:
                distractor_hit = True
                break

    passed = (len(missing) == 0) and bool(gold_parts) and not distractor_hit
    return passed, {
        "matched": matched,
        "missing": missing,
        "distractor_hit": distractor_hit,
    }


# ---------------------------------------------------------------------------
# Pillar 7: 16 Curated Real-World Prose / Writing / Editing Prompts (Optional)
# ---------------------------------------------------------------------------

PROSE_PROMPTS: List[Dict[str, str]] = [
    {
        "_id": "prose_01",
        "category": "executive_memo",
        "prompt": "Write a crisp 180-word executive memo explaining why a distributed search team should postpone a schema migration by two weeks after discovering tail-latency regressions during canary load testing. Use concrete trade-offs and avoid corporate clichés.",
    },
    {
        "_id": "prose_02",
        "category": "incident_postmortem",
        "prompt": "Draft the root-cause and remediation sections of a blameless postmortem for a 38-minute API outage caused by an expired internal TLS certificate on a connection pooler. Keep it concrete, candid, and actionable.",
    },
    {
        "_id": "prose_03",
        "category": "technical_explanation",
        "prompt": "Explain how quantized KV caches preserve long-context memory headroom—and where per-head vs. per-token scaling matters—to a senior systems engineer who knows CUDA/HIP memory hierarchy well but has never implemented attention kernels.",
    },
    {
        "_id": "prose_04",
        "category": "editing_compression",
        "prompt": "Tighten the following bloated paragraph by at least 45% without losing a single technical fact or nuance:\n\n'In order to effectively ensure that our nightly data ingestion pipelines are able to consistently maintain a high level of reliability across all regional clusters, it is fundamentally important that engineers take the time to implement idempotent write operations, configure exponential backoff with randomized jitter on transient network failures, and continuously monitor dead-letter queue depths so that silent schema mismatches are surfaced prior to downstream analytics tables becoming stale or inaccurate.'",
    },
    {
        "_id": "prose_05",
        "category": "code_review_rewrite",
        "prompt": "Rewrite this blunt code-review comment so it is respectful, specific, and collaborative while keeping the exact technical critique intact:\n\n'This PR is way too big and the retry logic is completely broken because you retry 400s and swallow timeouts silently. Split it up and fix the error handling before asking for review again.'",
    },
    {
        "_id": "prose_06",
        "category": "release_notes",
        "prompt": "Write customer-facing release notes for v2.4 of a local developer CLI tool that adds: (1) incremental SQLite index caching (3.2x faster cold starts), (2) automatic dark/light terminal theme detection, and (3) a fix for truncated UTF-8 diffs on Windows paths.",
    },
    {
        "_id": "prose_07",
        "category": "structured_synthesis",
        "prompt": "Compare three architectural choices for multi-tenant rate limiting—in-memory token buckets per node, centralized Redis Lua sliding windows, and hybrid local quota leases—across latency, burst accuracy, failure mode, and operational complexity.",
    },
    {
        "_id": "prose_08",
        "category": "persuasive_counterargument",
        "prompt": "Write a fair, well-reasoned 250-word counterargument to the claim that 'all internal microservices should be consolidated into a single monorepo immediately.' Acknowledge when monorepos win before making the case for selective boundaries.",
    },
    {
        "_id": "prose_09",
        "category": "narrative_vignette",
        "prompt": "Write a 220-word vivid scene set inside a coastal weather observatory at 4:00 AM as a winter storm knocks out grid power and the backup diesel generator kicks in. Focus on sensory details and restrained prose rather than melodrama.",
    },
    {
        "_id": "prose_10",
        "category": "customer_escalation",
        "prompt": "Draft a calm, transparent email to an enterprise customer whose scheduled billing export failed overnight due to a timezone edge case on daylight-saving transition day. Explain what happened, confirm zero data loss, and state the exact fix timeline.",
    },
    {
        "_id": "prose_11",
        "category": "rfp_design_summary",
        "prompt": "Summarize a design proposal for replacing polling webhooks with signed server-sent events in a 5-bullet architecture brief tailored for a security review board.",
    },
    {
        "_id": "prose_12",
        "category": "tone_adaptation",
        "prompt": "Explain why floating-point rounding causes `0.1 + 0.2 != 0.3` in two short, distinct versions: first for a curious 12-year-old, and second for a finance team auditing cent-level ledger discrepancies.",
    },
    {
        "_id": "prose_13",
        "category": "research_abstract",
        "prompt": "Write a clear, sober 160-word technical abstract for an engineering study showing that 3-bit mixed-precision quantization preserves 99.1% of coding and tool-use accuracy at 128K context while reducing VRAM footprint by 58% compared to 8-bit weights.",
    },
    {
        "_id": "prose_14",
        "category": "user_documentation",
        "prompt": "Write a concise troubleshooting guide entry titled 'Diagnosing Stalled Long-Context Requests' with Symptoms, Likely Causes, Step-by-Step Verification, and Resolution.",
    },
    {
        "_id": "prose_15",
        "category": "editorial_critique",
        "prompt": "Critique the clarity and structure of a product landing page headline that reads: 'Unleash Next-Gen Synergistic Autonomous AI Workflows for Seamless Enterprise Transformation.' Propose three sharper, grounded alternatives for a developer-tools product.",
    },
    {
        "_id": "prose_16",
        "category": "policy_clarification",
        "prompt": "Draft a clear 200-word internal engineering guideline on when to use deterministic greedy decoding versus low-temperature sampling in automated regression benchmarks, including how to report statistical variance honestly.",
    },
]

_TELEMETRY_PROMPTS = [
    "Write a detailed, well-structured technical overview of how B-trees and LSM-trees organize disk pages, handle write amplification, and balance point lookups against range scans. Aim for roughly 300 words.",
    "Explain the lifecycle of a TCP connection from the three-way handshake through congestion control (CUBIC and BBR) to graceful teardown, including TIME_WAIT and why half-open sockets occur. Aim for roughly 300 words.",
]


# ---------------------------------------------------------------------------
# Pillar 1: Telemetry & Live Throughput Runner (c=1 + c=6 + /metrics)
# ---------------------------------------------------------------------------

def run_telemetry_pillar(
    *,
    args: argparse.Namespace,
    api_key: str,
    model: str,
    cvec: Any,
    extra_headers: Dict[str, str],
    out_dir: pathlib.Path,
) -> Dict[str, Any]:
    ckpt_path = out_dir / "telemetry.json"
    if args.resume and ckpt_path.is_file():
        cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if cached.get("ok") or not args.retry_errors:
            print(
                f"\n[telemetry] cached c1={cached.get('c1_decode_tok_s', 0):.1f} tok/s | "
                f"c{cached.get('batch_conc', 6)}={cached.get('batch_agg_tok_s', 0):.1f} tok/s",
                flush=True,
            )
            return cached

    batch_c = max(2, int(args.telemetry_batch))
    max_tok = min(512, args.max_tokens) if args.max_tokens > 0 else PILLAR_META["telemetry"]["default_max_tokens"]
    print(f"\n[telemetry] Probing c=1 (2 prompts) + c={batch_c} batched live decode (max_tokens={max_tok})...", flush=True)

    def _one_probe(prompt_txt: str, seed_offset: int) -> Dict[str, Any]:
        payload = build_chat_payload(
            model=model,
            messages=[{"role": "user", "content": prompt_txt}],
            max_tokens=max_tok,
            temperature=args.temperature,
            seed=args.seed + seed_offset,
            control_vector=cvec,
            reasoning_effort=args.reasoning_effort,
            top_p=args.top_p,
            top_k=args.top_k,
        )
        return execute_chat(
            base_url=args.base_url,
            api_key=api_key,
            payload=payload,
            timeout=args.timeout,
            stream=args.stream,
            extra_headers=extra_headers,
        )

    c1_results: List[Dict[str, Any]] = []
    c1_errors = 0
    for idx, p in enumerate(_TELEMETRY_PROMPTS):
        try:
            r = _one_probe(p, idx)
            c1_results.append(r)
        except Exception as exc:
            c1_errors += 1
            c1_results.append({"error": repr(exc)[:200], "completion_tokens": 0, "decode_tok_s": 0.0, "ttft_s": 0.0, "latency_s": 0.0})

    c1_ok = [r for r in c1_results if not r.get("error") and r.get("completion_tokens", 0) > 0]
    c1_tok_s = round(statistics.mean(r["decode_tok_s"] for r in c1_ok), 2) if c1_ok else 0.0
    c1_ttft_ms = round(1000.0 * statistics.mean(r["ttft_s"] for r in c1_ok), 1) if c1_ok else 0.0

    batch_prompts = [_TELEMETRY_PROMPTS[i % len(_TELEMETRY_PROMPTS)] for i in range(batch_c)]
    t_b0 = time.monotonic()
    batch_results: List[Dict[str, Any]] = []
    batch_errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_c) as pool:
        futs = [pool.submit(_one_probe, p, 100 + i) for i, p in enumerate(batch_prompts)]
        for fut in concurrent.futures.as_completed(futs):
            try:
                batch_results.append(fut.result())
            except Exception as exc:
                batch_errors += 1
                batch_results.append({"error": repr(exc)[:200], "completion_tokens": 0, "decode_tok_s": 0.0, "ttft_s": 0.0, "latency_s": 0.0})
    batch_wall_s = max(1e-6, time.monotonic() - t_b0)
    b_ok = [r for r in batch_results if not r.get("error") and r.get("completion_tokens", 0) > 0]
    b_tot_toks = sum(int(r.get("completion_tokens") or 0) for r in b_ok)
    b_agg_tok_s = round(b_tot_toks / batch_wall_s, 2) if b_tot_toks else 0.0
    b_per_stream_tok_s = round(statistics.mean(r["decode_tok_s"] for r in b_ok), 2) if b_ok else 0.0
    b_ttft_ms = round(1000.0 * statistics.mean(r["ttft_s"] for r in b_ok), 1) if b_ok else 0.0

    metrics_snap = scrape_server_metrics(args.base_url, api_key, metrics_url=args.metrics_url)

    out = {
        "pillar": "telemetry",
        "ok": (len(c1_ok) > 0 and len(b_ok) > 0),
        "c1_decode_tok_s": c1_tok_s,
        "c1_ttft_ms": c1_ttft_ms,
        "c1_errors": c1_errors,
        "batch_conc": batch_c,
        "batch_agg_tok_s": b_agg_tok_s,
        "batch_per_stream_tok_s": b_per_stream_tok_s,
        "batch_ttft_ms": b_ttft_ms,
        "batch_wall_s": round(batch_wall_s, 3),
        "batch_total_tokens": b_tot_toks,
        "batch_errors": batch_errors,
        "server_metrics": metrics_snap,
    }
    (out_dir / "telemetry.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    hb_env = os.environ.get("HEARTBEAT_FILE", "").strip()
    if hb_env:
        try:
            pathlib.Path(hb_env).write_text(f"{time.time():.3f}\n", encoding="utf-8")
        except OSError:
            pass
    print(
        f"  ==> [Telemetry] c=1: {c1_tok_s:.1f} tok/s (TTFT {c1_ttft_ms:.0f} ms) | "
        f"c={batch_c}: {b_agg_tok_s:.1f} agg tok/s ({b_per_stream_tok_s:.1f}/stream, TTFT {b_ttft_ms:.0f} ms) | "
        f"/metrics={'OK' if metrics_snap.get('available') else 'n/a'}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Unified Resumable Pillar Evaluator (BFCL, BCB-Hard, AIME, IFBench, RULER, Prose)
# ---------------------------------------------------------------------------

def _build_pillar_messages(
    pillar: str,
    row: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]], Dict[str, str]]:
    tools: Optional[List[Dict[str, Any]]] = None
    bfcl_name_map: Dict[str, str] = {}

    if pillar == "bfcl":
        messages = row["question"][0]
        tools, bfcl_name_map = bfcl_functions_to_openai_tools(row["function"])
    elif pillar == "bcb_hard":
        prompt_txt = str(row["instruct_prompt"] if args.bcb_split == "instruct" else row["complete_prompt"])
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert Python engineer. Solve the task completely and accurately. "
                    "Include all necessary imports and output valid Python code inside a single ```python``` block."
                ),
            },
            {"role": "user", "content": prompt_txt},
        ]
    elif pillar == "aime":
        messages = [
            {
                "role": "user",
                "content": (
                    f"{row['problem']}\n\n"
                    "Solve carefully step by step. The answer is an integer from 0 to 999. "
                    "Put your final integer answer inside \\boxed{}."
                ),
            }
        ]
    elif pillar == "ifbench":
        messages = [{"role": "user", "content": row["prompt"]}]
    elif pillar == "ruler":
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise long-context analyst. Answer using ONLY exact values "
                    "found in the archive. Be concise and include every requested identifier verbatim."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"=== ARCHIVE START ===\n{row['context']}\n=== ARCHIVE END ===\n\n"
                    f"Question: {row['question']}"
                ),
            },
        ]
    elif pillar == "prose":
        messages = [{"role": "user", "content": row["prompt"]}]
    else:
        raise ValueError(f"Unknown pillar: {pillar}")

    return messages, tools, bfcl_name_map


def run_scored_pillar(
    pillar: str,
    rows: List[Dict[str, Any]],
    *,
    args: argparse.Namespace,
    api_key: str,
    model: str,
    cvec: Any,
    extra_headers: Dict[str, str],
    out_dir: pathlib.Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    ckpt_path = out_dir / f"{pillar}.jsonl"
    records = load_checkpoint(ckpt_path, retry_errors=args.retry_errors) if args.resume else {}
    if not args.resume and ckpt_path.exists():
        ckpt_path.unlink()

    todo = [r for r in rows if str(r["_id"]) not in records]
    max_tok = args.max_tokens if args.max_tokens > 0 else PILLAR_META[pillar]["default_max_tokens"]
    workers = max(1, args.ruler_conc if pillar == "ruler" else args.conc)

    print(
        f"\n[{pillar}] total={len(rows)} cached={len(records)} remaining={len(todo)} "
        f"conc={workers} max_tokens={max_tok} stream={args.stream}",
        flush=True,
    )

    if todo:
        lock = threading.Lock()
        t_start = time.monotonic()
        done_now = 0
        with open(ckpt_path, "a", encoding="utf-8") as cf:
            def _eval_row(row: Dict[str, Any]) -> Dict[str, Any]:
                item_id = str(row["_id"])
                messages, tools, bfcl_name_map = _build_pillar_messages(pillar, row, args)
                payload = build_chat_payload(
                    model=model,
                    messages=messages,
                    max_tokens=max_tok,
                    temperature=args.temperature,
                    seed=args.seed,
                    control_vector=cvec,
                    reasoning_effort=args.reasoning_effort,
                    tools=tools,
                    top_p=args.top_p,
                    top_k=args.top_k,
                )
                rec: Dict[str, Any] = {
                    "id": item_id,
                    "pillar": pillar,
                    "ok": False,
                    "pass": False,
                    "error": "",
                    "finish_reason": "",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "latency_s": 0.0,
                    "ttft_s": 0.0,
                    "decode_tok_s": 0.0,
                    "loop_detected": False,
                    "loop_reason": "",
                }
                t0 = time.monotonic()
                try:
                    parsed = execute_chat(
                        base_url=args.base_url,
                        api_key=api_key,
                        payload=payload,
                        timeout=args.timeout,
                        stream=args.stream,
                        extra_headers=extra_headers,
                    )
                    content = parsed["content"]
                    reasoning = parsed["reasoning"]
                    fin = parsed["finish_reason"]
                    is_loop, loop_reason = detect_repetition_loop(
                        (reasoning + "\n" + content) if reasoning else content,
                        finish_reason=fin,
                    )
                    x_ttc = parsed.get("_x_ttc") or {}
                    rec.update(
                        ok=True,
                        finish_reason=fin,
                        prompt_tokens=parsed["prompt_tokens"],
                        completion_tokens=parsed["completion_tokens"],
                        total_tokens=parsed["total_tokens"],
                        ttft_s=parsed["ttft_s"],
                        decode_tok_s=parsed["decode_tok_s"],
                        content_chars=len(content),
                        reasoning_chars=len(reasoning),
                        cjk_content_chars=len(_CJK_RE.findall(content)),
                        cjk_reasoning_chars=len(_CJK_RE.findall(reasoning)),
                        loop_detected=is_loop,
                        loop_reason=loop_reason,
                        ttc_eff_n=int(x_ttc.get("x-ttc-effective-n", 1))
                        if str(x_ttc.get("x-ttc-effective-n", "1")).isdigit()
                        else 1,
                    )

                    if pillar == "bfcl":
                        calls = extract_bfcl_calls(parsed, bfcl_name_map)
                        rec["pass"] = grade_bfcl_item(calls, row["ground_truth"])
                        rec["split"] = row.get("split", "simple")
                        rec["pred_calls"] = [{"name": n, "args": a} for n, a in calls]
                    elif pillar == "bcb_hard":
                        rec["response"] = content
                        if args.bcb_grader == "defer":
                            extracted = extract_bcb_code(content)
                            is_empty = not extracted.strip()
                            rec["pass"] = False
                            rec["grade_reason"] = "empty_code" if is_empty else "deferred"
                            rec["empty_code"] = is_empty
                        else:
                            ok_g, err_g = grade_bcb_hard_item(
                                row,
                                content,
                                grader_mode=args.bcb_grader,
                                python_bin=args.bcb_python or None,
                                timeout_s=args.bcb_timeout,
                            )
                            rec["pass"] = bool(ok_g)
                            rec["grade_reason"] = err_g
                            rec["empty_code"] = (err_g == "empty_code")
                        if rec.get("empty_code") and fin == "length" and not rec["loop_detected"]:
                            rec["loop_detected"] = True
                            rec["loop_reason"] = "empty_code_length_collapse"
                    elif pillar == "aime":
                        ok_g, pred_i, gold_i = grade_aime_item(content, str(row["answer"]))
                        rec["pass"] = bool(ok_g)
                        rec["pred"] = pred_i
                        rec["gold"] = gold_i
                        rec["year"] = int(row["year"])
                    elif pillar == "ifbench":
                        rec["response"] = content
                    elif pillar == "ruler":
                        ok_g, ginfo = grade_ruler_item(content, row)
                        rec["pass"] = bool(ok_g)
                        rec["subtask"] = row["subtask"]
                        rec["tier_tokens"] = row["tier_tokens"]
                        rec["tier_label"] = row["tier_label"]
                        rec["gold"] = row["gold"]
                        rec["missing"] = ginfo["missing"]
                        rec["distractor_hit"] = ginfo["distractor_hit"]
                        rec["pred_preview"] = content[:240]
                    elif pillar == "prose":
                        lex = compute_lexical_diversity(content)
                        rec["pass"] = bool(content.strip()) and not is_loop
                        rec["category"] = row["category"]
                        rec["prompt"] = row["prompt"]
                        rec["response"] = content
                        rec["word_count"] = int(lex["word_count"])
                        rec["distinct_2"] = lex["distinct_2"]
                        rec["distinct_3"] = lex["distinct_3"]
                except Exception as exc:
                    rec["error"] = repr(exc)[:360]
                rec["latency_s"] = round(time.monotonic() - t0, 3)
                return rec

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_eval_row, r) for r in todo]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    with lock:
                        records[rec["id"]] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        hb_env = os.environ.get("HEARTBEAT_FILE", "").strip()
                        if hb_env:
                            try:
                                pathlib.Path(hb_env).write_text(f"{time.time():.3f}\n", encoding="utf-8")
                            except OSError:
                                pass
                        done_now += 1
                        step = max(1, min(20, len(todo)))
                        if done_now % step == 0 or done_now == len(todo):
                            n_p = sum(1 for x in records.values() if x.get("pass"))
                            toks = sum(int(x.get("completion_tokens") or 0) for x in records.values())
                            dt = time.monotonic() - t_start
                            print(
                                f"  [{pillar}] {len(records)}/{len(rows)} done "
                                f"(pass={n_p}, comp_tok={toks:,}, elapsed={dt:.1f}s)",
                                flush=True,
                            )

    if pillar == "ifbench" and records:
        print("  [ifbench] Running official allenai/IFBench deterministic verifier...", flush=True)
        present_rows = [r for r in rows if str(r["_id"]) in records]
        resp_map = {str(r["_id"]): str(records[str(r["_id"])].get("response") or "") for r in present_rows}
        graded = grade_ifbench_batch(present_rows, resp_map)
        for iid, g in graded.items():
            if iid in records:
                records[iid]["pass"] = bool(g["strict_pass"])
                records[iid]["strict_pass"] = bool(g["strict_pass"])
                records[iid]["loose_pass"] = bool(g["loose_pass"])
                records[iid]["n_instructions"] = int(g["n_instructions"])
                records[iid]["n_strict_followed"] = int(g["n_strict_followed"])
                records[iid]["n_loose_followed"] = int(g["n_loose_followed"])
        with open(out_dir / "ifbench_graded.jsonl", "w", encoding="utf-8") as gf:
            for r in rows:
                rid = str(r["_id"])
                if rid in records:
                    gf.write(json.dumps(records[rid], ensure_ascii=False) + "\n")

    if pillar == "prose" and records:
        with open(out_dir / "prose_outputs.jsonl", "w", encoding="utf-8") as pf:
            for r in rows:
                rid = str(r["_id"])
                if rid in records:
                    rec = records[rid]
                    pf.write(
                        json.dumps(
                            {
                                "id": rid,
                                "category": r["category"],
                                "prompt": r["prompt"],
                                "response": rec.get("response", ""),
                                "completion_tokens": rec.get("completion_tokens", 0),
                                "distinct_2": rec.get("distinct_2", 0.0),
                                "distinct_3": rec.get("distinct_3", 0.0),
                                "loop_detected": rec.get("loop_detected", False),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    ordered = [records[str(r["_id"])] for r in rows if str(r["_id"]) in records]
    summary = summarize_pillar(pillar, rows, ordered)
    print(
        f"  ==> [{summary['label']}] Acc={summary['accuracy_pct']:.2f}% "
        f"({summary['n_pass']}/{summary['n_total']}) | AvgTok={summary['avg_completion_tokens']:.1f} "
        f"| Loops={summary['loops']} Trunc={summary['truncated']} Err={summary['errors']}",
        flush=True,
    )
    return summary, ordered


def summarize_pillar(
    pillar: str,
    rows: List[Dict[str, Any]],
    ordered: List[Dict[str, Any]],
) -> Dict[str, Any]:
    n_total = len(rows)
    n_done = len(ordered)
    n_pass = sum(1 for r in ordered if r.get("pass"))
    n_err = sum(1 for r in ordered if not r.get("ok"))
    n_trunc = sum(1 for r in ordered if r.get("finish_reason") == "length")
    n_loop = sum(1 for r in ordered if r.get("loop_detected"))
    comp_toks = sum(int(r.get("completion_tokens") or 0) for r in ordered)
    prompt_toks = sum(int(r.get("prompt_tokens") or 0) for r in ordered)
    tok_speeds = [float(r["decode_tok_s"]) for r in ordered if r.get("ok") and float(r.get("decode_tok_s") or 0) > 0]
    ttfts = [float(r["ttft_s"]) for r in ordered if r.get("ok") and float(r.get("ttft_s") or 0) > 0]

    extra: Dict[str, Any] = {}
    if pillar == "bcb_hard" and ordered:
        extra["empty_code"] = sum(1 for r in ordered if r.get("empty_code") or r.get("grade_reason") == "empty_code")
        n_def = sum(1 for r in ordered if r.get("grade_reason") == "deferred")
        if n_def:
            extra["deferred"] = n_def
    elif pillar == "aime" and ordered:
        for yr in (2024, 2025):
            sub = [r for r in ordered if int(r.get("year") or 0) == yr]
            if sub:
                yp = sum(1 for r in sub if r.get("pass"))
                extra[f"aime_{yr}"] = {"n": len(sub), "pass": yp, "pct": round(100.0 * yp / len(sub), 2)}
        extra["gt_8k_tokens"] = sum(1 for r in ordered if int(r.get("completion_tokens") or 0) > 8192)
    elif pillar == "ifbench" and ordered:
        n_loose = sum(1 for r in ordered if r.get("loose_pass"))
        tot_ins = sum(int(r.get("n_instructions") or 0) for r in ordered)
        fol_s = sum(int(r.get("n_strict_followed") or 0) for r in ordered)
        fol_l = sum(int(r.get("n_loose_followed") or 0) for r in ordered)
        extra = {
            "loose_prompt_pct": round(100.0 * n_loose / max(1, n_total), 2),
            "strict_inst_pct": round(100.0 * fol_s / max(1, tot_ins), 2),
            "loose_inst_pct": round(100.0 * fol_l / max(1, tot_ins), 2),
        }
    elif pillar == "ruler" and ordered:
        by_tier: Dict[str, Dict[str, Any]] = {}
        tiers_seen = sorted({int(r.get("tier_tokens") or 0) for r in ordered if r.get("tier_tokens")})
        for t in tiers_seen:
            sub = [r for r in ordered if int(r.get("tier_tokens") or 0) == t]
            tl = format_ctx_label(t)
            tp = sum(1 for r in sub if r.get("pass"))
            by_tier[tl] = {"n": len(sub), "pass": tp, "pct": round(100.0 * tp / max(1, len(sub)), 2)}
        by_sub: Dict[str, Dict[str, Any]] = {}
        for st in ("mniah", "vt"):
            sub = [r for r in ordered if r.get("subtask") == st]
            if sub:
                sp = sum(1 for r in sub if r.get("pass"))
                by_sub[st] = {"n": len(sub), "pass": sp, "pct": round(100.0 * sp / len(sub), 2)}
        extra["by_tier"] = by_tier
        extra["by_subtask"] = by_sub
    elif pillar == "prose" and ordered:
        ok_rows = [r for r in ordered if r.get("ok")]
        if ok_rows:
            extra["avg_distinct_2"] = round(statistics.mean(float(r.get("distinct_2") or 0.0) for r in ok_rows), 4)
            extra["avg_distinct_3"] = round(statistics.mean(float(r.get("distinct_3") or 0.0) for r in ok_rows), 4)
            extra["avg_words"] = round(statistics.mean(float(r.get("word_count") or 0.0) for r in ok_rows), 1)

    return {
        "pillar": pillar,
        "label": PILLAR_META[pillar]["label"],
        "n_total": n_total,
        "n_done": n_done,
        "n_pass": n_pass,
        "accuracy_pct": round(100.0 * n_pass / max(1, n_total), 2),
        "completion_tokens": comp_toks,
        "prompt_tokens": prompt_toks,
        "avg_completion_tokens": round(comp_toks / max(1, n_done), 1),
        "errors": n_err,
        "truncated": n_trunc,
        "trunc_rate_pct": round(100.0 * n_trunc / max(1, n_done), 2),
        "loops": n_loop,
        "loop_rate_pct": round(100.0 * n_loop / max(1, n_done), 2),
        "median_decode_tok_s": round(statistics.median(tok_speeds), 2) if tok_speeds else 0.0,
        "median_ttft_ms": round(1000.0 * statistics.median(ttfts), 1) if ttfts else 0.0,
        "extra": extra,
    }


def format_single_run_markdown(summary: Dict[str, Any]) -> str:
    meta = summary["meta"]
    pillars = summary["pillars"]
    tel = summary.get("telemetry") or {}
    health = summary.get("health") or {}

    lines = [
        f"# Radiance QuantBench Report — `{meta['label']}`",
        "",
        f"- **Model:** `{meta['model']}` | **Control Vector:** `{meta['control_vector']}` "
        f"| **Effort:** `{meta['reasoning_effort']}` | **Temp:** `{meta['temperature']}` "
        f"| **Context Targets:** `{meta['context_targets']}` (cap `{format_ctx_label(meta['model_max_ctx'])}`)",
    ]
    if meta.get("kld") is not None:
        top1_s = f" | **Top-1 Agree:** `{meta['top1_agree']:.2f}%`" if meta.get("top1_agree") is not None else ""
        lines.append(f"- **Distributional Baseline:** Multi-Domain KLD = `{meta['kld']:.5f}`{top1_s}")
    if tel:
        lines.append(
            f"- **Live Throughput:** `c=1`: `{tel.get('c1_decode_tok_s', 0):.1f} tok/s` "
            f"(TTFT `{tel.get('c1_ttft_ms', 0):.0f} ms`) | "
            f"`c={tel.get('batch_conc', 6)}`: `{tel.get('batch_agg_tok_s', 0):.1f} agg tok/s` "
            f"(`{tel.get('batch_per_stream_tok_s', 0):.1f}/stream`)"
        )
    lines.append("")
    lines.append("| Pillar | Items | Score | Avg Out Tok | Loops | Trunc | Errors |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for p in ("bfcl", "bcb_hard", "aime", "ifbench", "ruler", "prose"):
        if p not in pillars:
            continue
        s = pillars[p]
        if p == "prose":
            d3 = (s.get("extra") or {}).get("avg_distinct_3", 0.0)
            score_s = f"saved (D3={d3:.3f})"
        else:
            score_s = f"{s['accuracy_pct']:.2f}% ({s['n_pass']}/{s['n_total']})"
        lines.append(
            f"| **{s['label']}** | {s['n_total']:,} | {score_s} | {s['avg_completion_tokens']:.1f} "
            f"| {s['loops']} ({s['loop_rate_pct']:.1f}%) | {s['truncated']} ({s['trunc_rate_pct']:.1f}%) | {s['errors']} |"
        )
    lines.append(
        f"| **MACRO / HEALTH TOTAL** | **{health.get('total_items', 0):,}** "
        f"| **{health.get('macro_accuracy_pct', 0.0):.2f}%** | **{health.get('avg_output_tokens', 0.0):.1f}** "
        f"| **{health.get('total_loops', 0)} ({health.get('loop_rate_pct', 0.0):.2f}%)** "
        f"| **{health.get('total_truncated', 0)} ({health.get('trunc_rate_pct', 0.0):.2f}%)** "
        f"| **{health.get('total_errors', 0)}** |"
    )
    if "ruler" in pillars and (pillars["ruler"].get("extra") or {}).get("by_tier"):
        lines.append("")
        lines.append("### RULER Breakdown by Context Tier")
        tiers_map = pillars["ruler"]["extra"]["by_tier"]
        lines.append("| Tier | Pass | Accuracy |")
        lines.append("|---|---:|---:|")
        for tl, info in tiers_map.items():
            lines.append(f"| **{tl}** | {info['pass']}/{info['n']} | {info['pct']:.2f}% |")
    lines.append("")
    return "\n".join(lines)


def regrade_bcb_dir(
    *,
    out_dir: pathlib.Path,
    data_dir: Optional[str | pathlib.Path] = None,
    python_bin: Optional[str] = None,
    timeout_s: float = 60.0,
    workers: int = 8,
) -> Dict[str, Any]:
    """CPU-only: grade saved bcb_hard.jsonl responses locally and update quantbench_summary.json."""
    ckpt_path = out_dir / "bcb_hard.jsonl"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing {ckpt_path}")
    rows = load_bcb_hard_dataset(data_dir=data_dir)
    records = load_checkpoint(ckpt_path, retry_errors=False)
    present_rows = [r for r in rows if str(r["_id"]) in records]
    print(f"[regrade-bcb] Grading {len(present_rows)}/{len(rows)} BigCodeBench-Hard items in {out_dir} (workers={workers})...", flush=True)

    def _grade_one(row: Dict[str, Any]) -> Tuple[str, bool, str]:
        iid = str(row["_id"])
        rec = records[iid]
        if not rec.get("ok"):
            return iid, False, rec.get("error") or "request_error"
        resp = str(rec.get("response") or "")
        ok_g, err_g = grade_bcb_hard_item(
            row,
            resp,
            grader_mode="local",
            python_bin=python_bin,
            timeout_s=timeout_s,
        )
        return iid, bool(ok_g), err_g

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_grade_one, r) for r in present_rows]
        for fut in concurrent.futures.as_completed(futs):
            iid, ok_g, err_g = fut.result()
            rec = records[iid]
            rec["pass"] = ok_g
            rec["grade_reason"] = err_g
            rec["empty_code"] = (err_g == "empty_code")
            if rec["empty_code"] and rec.get("finish_reason") == "length" and not rec.get("loop_detected"):
                rec["loop_detected"] = True
                rec["loop_reason"] = "empty_code_length_collapse"
            done += 1
            if done % 25 == 0 or done == len(present_rows):
                n_p = sum(1 for r in present_rows if records[str(r["_id"])].get("pass"))
                print(f"  [regrade-bcb] {done}/{len(present_rows)} graded (pass={n_p})", flush=True)

    ordered = [records[str(r["_id"])] for r in rows if str(r["_id"]) in records]
    tmp_ckpt = out_dir / "bcb_hard.jsonl.tmp"
    with open(tmp_ckpt, "w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_ckpt.replace(ckpt_path)

    bcb_summary = summarize_pillar("bcb_hard", present_rows if len(present_rows) != len(rows) else rows, ordered)
    print(
        f"  ==> [BigCodeBench-Hard] Acc={bcb_summary['accuracy_pct']:.2f}% "
        f"({bcb_summary['n_pass']}/{bcb_summary['n_total']}) | Empty={bcb_summary['extra'].get('empty_code', 0)}",
        flush=True,
    )

    sum_path = out_dir / "quantbench_summary.json"
    if sum_path.is_file():
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        pillars = summary.setdefault("pillars", {})
        pillars["bcb_hard"] = bcb_summary
        scored_accs = [
            pillars[p]["accuracy_pct"]
            for p in SCORED_PILLARS
            if p in pillars and pillars[p].get("n_done", 0) > 0
        ]
        health = summary.setdefault("health", {})
        health["macro_accuracy_pct"] = round(statistics.mean(scored_accs), 2) if scored_accs else 0.0
        health["total_loops"] = sum(int(s.get("loops") or 0) for s in pillars.values())
        tot_done = max(1, int(health.get("total_done") or sum(int(s.get("n_done") or 0) for s in pillars.values())))
        health["loop_rate_pct"] = round(100.0 * health["total_loops"] / tot_done, 2)
        sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (out_dir / "quantbench_report.md").write_text(format_single_run_markdown(summary), encoding="utf-8")
        print(f"[regrade-bcb] Updated {sum_path} (new macro={health['macro_accuracy_pct']:.2f}%)", flush=True)
    return bcb_summary


# ---------------------------------------------------------------------------
# Dry-Run Verification (CPU-Only — ZERO GPU / HTTP Calls)
# ---------------------------------------------------------------------------

def run_dry_run(selected_pillars: List[str], args: argparse.Namespace) -> None:
    print(f"=== Radiance QuantBench v{__version__} --dry-run (CPU-Only — ZERO GPU / HTTP calls) ===", flush=True)
    data_dir = resolve_data_dir(args.data_dir)
    if (data_dir / "manifest.json").is_file():
        manifest = verify_data_manifest(data_dir)
        print(f"  [OK] manifest   : SHA-256 verified for {len(manifest.get('files', {}))} dataset files", flush=True)

    if "bfcl" in selected_pillars:
        bfcl_rows = load_bfcl_dataset(bfcl_split=args.bfcl_split, data_dir=data_dir)
        assert len(bfcl_rows) == 400, f"Expected 400 BFCL items, got {len(bfcl_rows)}"
        assert len({r["_id"] for r in bfcl_rows}) == 400
        tools, nmap = bfcl_functions_to_openai_tools(bfcl_rows[0]["function"])
        assert tools and nmap
        print(f"  [OK] bfcl       : {len(bfcl_rows)} items verified (AST grader ready)", flush=True)

    if "bcb_hard" in selected_pillars:
        bcb_rows = load_bcb_hard_dataset(data_dir=data_dir)
        assert len(bcb_rows) == 148, f"Expected 148 BCB-Hard items, got {len(bcb_rows)}"
        assert len({r["_id"] for r in bcb_rows}) == 148
        print(f"  [OK] bcb_hard   : {len(bcb_rows)} items verified (isolated unittest grader ready)", flush=True)

    if "aime" in selected_pillars:
        aime_rows = load_aime_dataset(data_dir=data_dir)
        assert len(aime_rows) == 60, f"Expected 60 AIME items, got {len(aime_rows)}"
        assert grade_aime_item("Hence \\boxed{042}.", "42")[0]
        print(f"  [OK] aime       : {len(aime_rows)} items verified (0..999 extractor ready)", flush=True)

    if "ifbench" in selected_pillars:
        ifb_rows = load_ifbench_dataset(data_dir=data_dir)
        assert len(ifb_rows) >= 294, f"Expected >=294 IFBench items, got {len(ifb_rows)}"
        assert len({r["_id"] for r in ifb_rows}) == len(ifb_rows)
        sample_row = ifb_rows[0]
        kw0 = sample_row["kwargs"][0]
        k1, k2, k3, k4, k5 = kw0["keyword1"], kw0["keyword2"], kw0["keyword3"], kw0["keyword4"], kw0["keyword5"]
        good_resp = (
            f"{k1} "
            + " ".join([k2] * 2) + " "
            + " ".join([k3] * 3) + " "
            + " ".join([k4] * 5) + " "
            + " ".join([k5] * 7)
        )
        res = grade_ifbench_batch([sample_row], {sample_row["_id"]: good_resp})
        assert res[sample_row["_id"]]["strict_pass"], f"IFBench verifier self-test failed: {res}"
        print(f"  [OK] ifbench    : {len(ifb_rows)} items verified; official allenai/IFBench verifier PASS", flush=True)

    if "ruler" in selected_pillars:
        tiers = resolve_ruler_tiers(args.context_targets, args.model_max_ctx)
        probes = generate_ruler_probes(tiers, total_probes=24, seed=args.seed)
        assert len(probes) == 24
        for p in (probes[0], probes[1], probes[-1]):
            ok_pass, _ = grade_ruler_item(" ".join(p["gold_parts"]), p)
            ok_fail, _ = grade_ruler_item("I could not locate the answer.", p)
            assert ok_pass and not ok_fail
        tier_str = ",".join(format_ctx_label(t) for t in tiers)
        print(f"  [OK] ruler      : {len(probes)} probes verified across tiers [{tier_str}] (seed={args.seed})", flush=True)

    if "prose" in selected_pillars:
        assert len(PROSE_PROMPTS) == 16
        assert len({p["_id"] for p in PROSE_PROMPTS}) == 16
        print(f"  [OK] prose      : {len(PROSE_PROMPTS)} curated prompts verified", flush=True)

    print(f"[PASS][dry-run] Radiance QuantBench ready for pillars: {selected_pillars}", flush=True)


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entrypoint
# ---------------------------------------------------------------------------

def parse_pillars_arg(spec: str, preset: str = "full") -> List[str]:
    s = (spec or "").strip().lower()
    if not s:
        if preset == "full":
            return list(PILLAR_ORDER)
        if preset in ("core", "quick"):
            return list(CORE_PILLARS)
        return list(PILLAR_ORDER)
    if s == "all":
        return list(PILLAR_ORDER)
    if s == "core":
        return list(CORE_PILLARS)
    items = [p.strip() for p in s.split(",") if p.strip()]
    bad = [p for p in items if p not in PILLAR_META]
    if bad:
        raise SystemExit(f"Unknown pillar(s): {bad}. Valid: all, core, or comma-separated {PILLAR_ORDER}")
    return items


def select_pillar_rows(
    pillar: str,
    rows: List[Dict[str, Any]],
    *,
    preset: str = "full",
    limit: int = 0,
) -> List[Dict[str, Any]]:
    """Apply explicit --limit or deterministic --preset quick slicing to a pillar's rows."""
    cap = int(limit) if int(limit) > 0 else (QUICK_PILLAR_LIMITS.get(pillar, 0) if preset == "quick" else 0)
    if cap <= 0 or len(rows) <= cap:
        return rows
    if pillar == "aime" and cap >= 2:
        # Keep balanced 2024 + 2025 split for quick AIME slices
        r24 = [r for r in rows if int(r.get("year") or 0) == 2024]
        r25 = [r for r in rows if int(r.get("year") or 0) == 2025]
        if r24 and r25:
            half = cap // 2
            return r24[:half] + r25[: cap - half]
    return rows[:cap]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="radiance-quantbench",
        description=(
            "Radiance QuantBench — Quantization Discrimination Benchmark Suite.\n"
            "Run `radiance-quantbench compare ...` to compare 2+ finished runs."
        ),
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible Radiance endpoint URL (auto-appends /v1 if omitted)")
    ap.add_argument("--model", default="", help="Model ID (auto-discovered via /v1/models if omitted)")
    ap.add_argument("--api-key", default=None, help="Optional API key (defaults to RADIANCE_API_KEY / OPENAI_API_KEY)")
    ap.add_argument("--api-key-file", default=None, help="Optional file containing API key")
    ap.add_argument("--data-dir", default="", help="Optional custom dataset directory (defaults to bundled data)")
    ap.add_argument(
        "--preset",
        default="full",
        choices=["full", "core", "quick"],
        help="Run preset: full (all 7 pillars), core (6 pillars, no prose), quick (~268 scored items across 5 pillars)",
    )
    ap.add_argument("--control-vector", default="omit", help="Optional Radiance control_vector: omit (default)|off|on|auto|<slot>|<a,b>")
    ap.add_argument("--ttc-n", type=int, default=0, help="Optional Native C++ TTC branch count (X-TTC-N)")
    ap.add_argument("--ttc-mode", default="", help="Optional Native C++ TTC mode (X-TTC-Mode)")
    ap.add_argument("--ttc-elastic", default="", help="Optional X-TTC-Elastic (true|false)")
    ap.add_argument("--ttc-early-cancel", default="", help="Optional X-TTC-Early-Cancel (true|false)")
    ap.add_argument("--reasoning-effort", default="default", help="default|none|low|medium|high|xhigh")
    ap.add_argument("--max-tokens", type=int, default=0, help="Override max_tokens across pillars (0 = pillar default)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 greedy default)")
    ap.add_argument("--top-p", type=float, default=None, help="Optional top_p")
    ap.add_argument("--top-k", type=int, default=None, help="Optional top_k")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed (42 default)")
    ap.add_argument("--context-targets", default="128k,256k", help="Canonical context targets (e.g. 128k,256k)")
    ap.add_argument("--model-max-ctx", type=int, default=262144, help="Model native max context tokens (default 262144 = 256K)")
    ap.add_argument(
        "--pillars",
        default="",
        help="Override --preset pillars: all, core (no prose), or comma-separated subset of: " + ",".join(PILLAR_ORDER),
    )
    ap.add_argument("--bfcl-split", default="simple", choices=["simple", "mixed"], help="BFCL 400 split")
    ap.add_argument("--bcb-split", default="instruct", choices=["instruct", "complete"], help="BigCodeBench-Hard prompt split")
    ap.add_argument("--bcb-grader", default="local", choices=["local", "docker", "defer"], help="BigCodeBench-Hard grader mode (defer saves responses for offline CPU grading)")
    ap.add_argument("--bcb-python", default="", help="Optional Python binary for BCB-Hard unittest grading")
    ap.add_argument("--bcb-timeout", type=float, default=60.0, help="Per-item BCB-Hard execution timeout")
    ap.add_argument("--regrade-bcb", action="store_true", help="CPU-only: re-grade saved bcb_hard.jsonl in --out-dir and update quantbench_summary.json")
    ap.add_argument("--conc", type=int, default=6, help="Concurrent requests for standard pillars")
    ap.add_argument("--ruler-conc", type=int, default=2, help="Concurrent requests for long-context RULER probes")
    ap.add_argument("--telemetry-batch", type=int, default=6, help="Batch concurrency for telemetry throughput probe")
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--metrics-url", default="", help="Optional Radiance Prometheus /metrics URL")
    ap.add_argument("--no-stream", dest="stream", action="store_false", help="Disable SSE streaming (enabled by default)")
    ap.set_defaults(stream=True)
    ap.add_argument("--out-dir", default="", help="Output directory for checkpoints, summary JSON, and report MD")
    ap.add_argument("--label", default="", help="Human-readable run label (e.g. 'MyModel-IQ4R')")
    ap.add_argument("--resume", action="store_true", help="Resume from existing per-pillar checkpoints")
    ap.add_argument("--retry-errors", action="store_true", help="Re-run errored items when resuming")
    ap.add_argument("--limit", type=int, default=0, help="Optional per-pillar item cap for smoke tests (0 = full)")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only verification of datasets/verifiers (0 GPU calls)")
    ap.add_argument("--kld", type=float, default=None, help="Optional Multi-Domain KLD vs reference")
    ap.add_argument("--top1-agree", type=float, default=None, help="Optional Top-1 agreement %% vs reference")
    ap.add_argument("--weights-gb", type=float, default=None, help="Optional quant weights footprint in GB")
    ap.add_argument("--kv-gb-per-128k", type=float, default=None, help="Optional i8 KV cache GB per 128K tokens")
    ap.add_argument("--runtime-overhead-gb", type=float, default=1.5, help="Runtime activation/headroom GB (default 1.5)")
    ap.add_argument("--vram-128k-gb", type=float, default=None, help="Optional measured peak VRAM at 128K in GB")
    ap.add_argument("--vram-ext-gb", type=float, default=None, help="Optional measured peak VRAM at extended target in GB")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    args.base_url = normalize_base_url(args.base_url)
    selected = parse_pillars_arg(args.pillars, preset=args.preset)

    if args.dry_run:
        run_dry_run(selected, args)
        return

    if args.regrade_bcb:
        if not args.out_dir:
            raise SystemExit("--regrade-bcb requires --out-dir pointing to a run directory with bcb_hard.jsonl")
        regrade_bcb_dir(
            out_dir=pathlib.Path(args.out_dir),
            data_dir=args.data_dir or None,
            python_bin=args.bcb_python or None,
            timeout_s=args.bcb_timeout,
            workers=max(1, args.conc),
        )
        return

    data_dir = resolve_data_dir(args.data_dir or None)
    api_key = resolve_api_key(args.api_key, args.api_key_file)
    model = args.model.strip() or discover_model(args.base_url, api_key)
    cvec = parse_control_vector_arg(args.control_vector)
    extra_headers = build_ttc_headers(
        ttc_n=args.ttc_n,
        ttc_mode=args.ttc_mode,
        ttc_elastic=args.ttc_elastic,
        ttc_early_cancel=args.ttc_early_cancel,
        control_vector_str=args.control_vector,
    )

    label = args.label.strip() or f"{model}_cv-{args.control_vector}_re-{args.reasoning_effort}"
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", label)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (DEFAULT_OUT_ROOT / safe)
    out_dir.mkdir(parents=True, exist_ok=True)

    ruler_tiers = resolve_ruler_tiers(args.context_targets, args.model_max_ctx)
    print(
        f"[Radiance QuantBench v{__version__}] label={label} preset={args.preset} model={model} url={args.base_url} "
        f"cvec={args.control_vector} effort={args.reasoning_effort} "
        f"pillars={','.join(selected)} ruler_tiers={[format_ctx_label(t) for t in ruler_tiers]} out={out_dir}",
        flush=True,
    )

    t_suite0 = time.monotonic()
    telemetry_res: Dict[str, Any] = {}
    pillar_summaries: Dict[str, Dict[str, Any]] = {}
    all_records: List[Dict[str, Any]] = []

    if "telemetry" in selected:
        telemetry_res = run_telemetry_pillar(
            args=args,
            api_key=api_key,
            model=model,
            cvec=cvec,
            extra_headers=extra_headers,
            out_dir=out_dir,
        )

    for pillar in selected:
        if pillar == "telemetry":
            continue
        if pillar == "bfcl":
            rows = select_pillar_rows("bfcl", load_bfcl_dataset(bfcl_split=args.bfcl_split, data_dir=data_dir), preset=args.preset, limit=args.limit)
        elif pillar == "bcb_hard":
            rows = select_pillar_rows("bcb_hard", load_bcb_hard_dataset(data_dir=data_dir), preset=args.preset, limit=args.limit)
        elif pillar == "aime":
            rows = select_pillar_rows("aime", load_aime_dataset(data_dir=data_dir), preset=args.preset, limit=args.limit)
        elif pillar == "ifbench":
            rows = select_pillar_rows("ifbench", load_ifbench_dataset(data_dir=data_dir), preset=args.preset, limit=args.limit)
        elif pillar == "ruler":
            ruler_total = QUICK_PILLAR_LIMITS["ruler"] if (args.preset == "quick" and args.limit <= 0) else 24
            rows = select_pillar_rows("ruler", generate_ruler_probes(ruler_tiers, total_probes=ruler_total, seed=args.seed), preset=args.preset, limit=args.limit)
        elif pillar == "prose":
            rows = select_pillar_rows("prose", list(PROSE_PROMPTS), preset=args.preset, limit=args.limit)
        else:
            continue

        ps, recs = run_scored_pillar(
            pillar,
            rows,
            args=args,
            api_key=api_key,
            model=model,
            cvec=cvec,
            extra_headers=extra_headers,
            out_dir=out_dir,
        )
        pillar_summaries[pillar] = ps
        all_records.extend(recs)

    scored_accs = [
        pillar_summaries[p]["accuracy_pct"]
        for p in SCORED_PILLARS
        if p in pillar_summaries and pillar_summaries[p]["n_done"] > 0
    ]
    macro_acc = round(statistics.mean(scored_accs), 2) if scored_accs else 0.0

    tot_items = sum(s["n_total"] for s in pillar_summaries.values())
    tot_done = sum(s["n_done"] for s in pillar_summaries.values())
    tot_comp = sum(s["completion_tokens"] for s in pillar_summaries.values())
    tot_prompt = sum(s["prompt_tokens"] for s in pillar_summaries.values())
    tot_err = sum(s["errors"] for s in pillar_summaries.values())
    tot_trunc = sum(s["truncated"] for s in pillar_summaries.values())
    tot_loops = sum(s["loops"] for s in pillar_summaries.values())
    all_tok_s = [
        float(r["decode_tok_s"])
        for r in all_records
        if r.get("ok") and float(r.get("decode_tok_s") or 0.0) > 0
    ]

    summary: Dict[str, Any] = {
        "schema_version": "radiance_quantbench_v1",
        "tool_version": __version__,
        "meta": {
            "label": label,
            "preset": args.preset,
            "model": model,
            "base_url": args.base_url,
            "control_vector": args.control_vector,
            "reasoning_effort": args.reasoning_effort,
            "temperature": args.temperature,
            "seed": args.seed,
            "stream": args.stream,
            "context_targets": args.context_targets,
            "model_max_ctx": args.model_max_ctx,
            "ruler_tiers": [format_ctx_label(t) for t in ruler_tiers],
            "pillars": selected,
            "kld": args.kld,
            "top1_agree": args.top1_agree,
            "weights_gb": args.weights_gb,
            "kv_gb_per_128k": args.kv_gb_per_128k,
            "runtime_overhead_gb": args.runtime_overhead_gb,
            "vram_128k_gb": args.vram_128k_gb,
            "vram_ext_gb": args.vram_ext_gb,
            "wall_time_s": round(time.monotonic() - t_suite0, 2),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "telemetry": telemetry_res,
        "pillars": pillar_summaries,
        "health": {
            "total_items": tot_items,
            "total_done": tot_done,
            "macro_accuracy_pct": macro_acc,
            "total_prompt_tokens": tot_prompt,
            "total_completion_tokens": tot_comp,
            "avg_output_tokens": round(tot_comp / max(1, tot_done), 1),
            "total_errors": tot_err,
            "total_truncated": tot_trunc,
            "trunc_rate_pct": round(100.0 * tot_trunc / max(1, tot_done), 2),
            "total_loops": tot_loops,
            "loop_rate_pct": round(100.0 * tot_loops / max(1, tot_done), 2),
            "median_task_decode_tok_s": round(statistics.median(all_tok_s), 2) if all_tok_s else 0.0,
        },
    }

    (out_dir / "quantbench_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = format_single_run_markdown(summary)
    (out_dir / "quantbench_report.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print(
        f"[Radiance QuantBench] Saved {out_dir / 'quantbench_summary.json'} "
        f"and {out_dir / 'quantbench_report.md'} (wall={summary['meta']['wall_time_s']:.1f}s)",
        flush=True,
    )
