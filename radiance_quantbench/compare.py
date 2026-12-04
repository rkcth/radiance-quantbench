"""Quant-vs-Quant Scorecard Comparator (Markdown + Discord Summary + Paired Stats + PNG)."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - Pillow is a declared dependency
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]

SCORED_PILLAR_SPECS = [
    ("bfcl", "BFCL", "(400, Tools)"),
    ("bcb_hard", "BigCodeBench-Hard", "(148, Code)"),
    ("aime", "AIME 2024+2025", "(60, Math)"),
    ("ifbench", "IFBench", "(300, OOD IF)"),
    ("ruler", "RULER Long-Ctx", "(24, 32K-256K)"),
]

_FONT_CANDIDATES_REG = [
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_FONT_CANDIDATES_BOLD = [
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
_FONT_CANDIDATES_ITALIC = [
    "/usr/share/fonts/truetype/noto/NotoSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


# ---------------------------------------------------------------------------
# Math: True Relative % Deltas, Paired McNemar Stats & Hardware-Tier VRAM Fit
# ---------------------------------------------------------------------------

def true_relative_delta_pct(cand: Optional[float], base: Optional[float]) -> Optional[float]:
    """Compute true relative percentage change: 100 * (cand - base) / base."""
    if cand is None or base is None:
        return None
    if abs(base) < 1e-12:
        return None
    return 100.0 * (cand - base) / abs(base)


def format_rel_delta(delta_pct: Optional[float], *, decimals: int = 2) -> str:
    if delta_pct is None:
        return "—"
    return f"{delta_pct:+.{decimals}f}%"


def mcnemar_exact_pvalue(ref_only: int, cand_only: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs (b, c)."""
    n = ref_only + cand_only
    if n == 0:
        return 1.0
    k = min(ref_only, cand_only)
    # Sum binomial probabilities for 0..k with p=0.5, multiplied by 2
    denom = 2.0 ** n
    tail = sum(math.comb(n, i) for i in range(k + 1)) / denom
    return min(1.0, 2.0 * tail)


def _load_pillar_pass_map(run_dir: pathlib.Path, pillar: str) -> Optional[Dict[str, bool]]:
    fname = "ifbench_graded.jsonl" if pillar == "ifbench" else f"{pillar}.jsonl"
    p = run_dir / fname
    if not p.is_file():
        return None
    out: Dict[str, bool] = {}
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = str(rec.get("id", ""))
            if rid:
                out[rid] = bool(rec.get("pass"))
    return out or None


def compute_paired_stats(
    base_run: Dict[str, Any],
    cand_run: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Compute per-pillar and overall paired win/loss/McNemar statistics when JSONLs exist."""
    base_src = base_run.get("_source_path")
    cand_src = cand_run.get("_source_path")
    if not base_src or not cand_src:
        return {}
    base_dir = pathlib.Path(base_src).parent
    cand_dir = pathlib.Path(cand_src).parent

    stats: Dict[str, Dict[str, Any]] = {}
    tot_n = tot_bp = tot_ro = tot_co = tot_bf = 0
    for pkey, _, _ in SCORED_PILLAR_SPECS:
        bm = _load_pillar_pass_map(base_dir, pkey)
        cm = _load_pillar_pass_map(cand_dir, pkey)
        if not bm or not cm:
            continue
        shared = sorted(set(bm.keys()) & set(cm.keys()))
        if not shared:
            continue
        bp = ro = co = bf = 0
        for iid in shared:
            b_ok, c_ok = bm[iid], cm[iid]
            if b_ok and c_ok:
                bp += 1
            elif b_ok and not c_ok:
                ro += 1
            elif not b_ok and c_ok:
                co += 1
            else:
                bf += 1
        stats[pkey] = {
            "n_shared": len(shared),
            "both_pass": bp,
            "ref_only": ro,
            "cand_only": co,
            "both_fail": bf,
            "net_delta": co - ro,
            "mcnemar_p": round(mcnemar_exact_pvalue(ro, co), 4),
        }
        tot_n += len(shared)
        tot_bp += bp
        tot_ro += ro
        tot_co += co
        tot_bf += bf

    if tot_n > 0:
        stats["_overall"] = {
            "n_shared": tot_n,
            "both_pass": tot_bp,
            "ref_only": tot_ro,
            "cand_only": tot_co,
            "both_fail": tot_bf,
            "net_delta": tot_co - tot_ro,
            "mcnemar_p": round(mcnemar_exact_pvalue(tot_ro, tot_co), 4),
        }
    return stats


def format_ctx_k(tokens: int) -> str:
    if tokens <= 0:
        return "OOM"
    k = tokens / 1024.0
    if k >= 100:
        return f"{int(round(k))}K"
    if abs(k - round(k)) < 0.05:
        return f"{int(round(k))}K"
    return f"{k:.1f}K"


def compute_vram_tier_fit(
    *,
    tier_gb: float,
    weights_gb: Optional[float],
    kv_gb_per_128k: Optional[float],
    runtime_overhead_gb: float = 1.5,
    model_max_ctx: int = 262144,
    vram_128k_measured_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute Free VRAM at 128K and Max Fitting Context for a given VRAM tier (GB)."""
    ext_target = min(int(model_max_ctx), 256 * 1024)
    if weights_gb is None and vram_128k_measured_gb is None:
        return {
            "tier_gb": tier_gb,
            "known": False,
            "fits_128k": None,
            "fits_ext": None,
            "free_at_128k_gb": None,
            "max_ctx_tokens": None,
            "max_ctx_label": "n/a",
            "status": "unknown",
        }

    kv_128 = float(kv_gb_per_128k) if kv_gb_per_128k is not None else 0.0
    if vram_128k_measured_gb is not None:
        used_128k = float(vram_128k_measured_gb)
        base_fixed = max(0.0, used_128k - kv_128) if kv_128 > 0 else used_128k
    else:
        base_fixed = float(weights_gb or 0.0) + float(runtime_overhead_gb)
        used_128k = base_fixed + kv_128

    free_128k = round(float(tier_gb) - used_128k, 2)
    fits_128k = free_128k >= 0.0

    if float(tier_gb) < base_fixed:
        max_ctx = 0
    elif kv_128 > 0.0:
        avail_for_kv = float(tier_gb) - base_fixed
        raw_ctx = int(math.floor((avail_for_kv / kv_128) * 131072.0 / 4096.0) * 4096)
        max_ctx = max(0, min(int(model_max_ctx), raw_ctx))
    else:
        max_ctx = int(model_max_ctx) if fits_128k else 0

    fits_ext = max_ctx >= ext_target and fits_128k
    if fits_ext:
        status = "ext_ok"
    elif fits_128k:
        status = "std_ok"
    elif max_ctx >= 32768:
        status = "sub_128k"
    else:
        status = "oom"

    return {
        "tier_gb": tier_gb,
        "known": True,
        "fits_128k": fits_128k,
        "fits_ext": fits_ext,
        "used_128k_gb": round(used_128k, 2),
        "free_at_128k_gb": free_128k,
        "max_ctx_tokens": max_ctx,
        "max_ctx_label": format_ctx_k(max_ctx),
        "ext_target_label": format_ctx_k(ext_target),
        "status": status,
    }


# ---------------------------------------------------------------------------
# Loading Summaries & Applying Optional CLI Overlays
# ---------------------------------------------------------------------------

def load_run_summary(path_str: str) -> Dict[str, Any]:
    p = pathlib.Path(path_str)
    if p.is_dir():
        cand = p / "quantbench_summary.json"
        if not cand.is_file():
            cand = p / "summary.json"
        if not cand.is_file():
            raise FileNotFoundError(f"No quantbench_summary.json found inside directory: {p}")
        p = cand
    if not p.is_file():
        raise FileNotFoundError(f"Summary file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    data.setdefault("meta", {})
    data.setdefault("pillars", data.get("tasks", {}))
    data.setdefault("telemetry", {})
    data.setdefault("health", {})
    if not data["meta"].get("label"):
        data["meta"]["label"] = p.parent.name
    data["_source_path"] = str(p)
    return data


def _parse_kv_floats(pairs: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"Expected label=value format, got: {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def apply_overrides(
    runs: List[Dict[str, Any]],
    *,
    kld_map: Dict[str, float],
    top1_map: Dict[str, float],
    weights_map: Dict[str, float],
    kv_128k_map: Dict[str, float],
    overhead_default: float,
) -> None:
    for idx, run in enumerate(runs):
        meta = run["meta"]
        label = str(meta.get("label", ""))
        keys = (label, str(idx))
        for k in keys:
            if k in kld_map:
                meta["kld"] = kld_map[k]
            if k in top1_map:
                meta["top1_agree"] = top1_map[k]
            if k in weights_map:
                meta["weights_gb"] = weights_map[k]
            if k in kv_128k_map:
                meta["kv_gb_per_128k"] = kv_128k_map[k]
        if meta.get("runtime_overhead_gb") is None:
            meta["runtime_overhead_gb"] = overhead_default
        if meta.get("model_max_ctx") is None:
            meta["model_max_ctx"] = 262144


def get_macro_accuracy(run: Dict[str, Any]) -> Optional[float]:
    pillars = run.get("pillars") or {}
    accs = [
        float(pillars[k]["accuracy_pct"])
        for k, _, _ in SCORED_PILLAR_SPECS
        if k in pillars and int(pillars[k].get("n_done") or 0) > 0
    ]
    if accs:
        return round(statistics.mean(accs), 2)
    h = run.get("health") or {}
    if h.get("macro_accuracy_pct") is not None:
        return float(h["macro_accuracy_pct"])
    return None


def get_pillar_acc(run: Dict[str, Any], pillar: str) -> Optional[float]:
    p = (run.get("pillars") or {}).get(pillar)
    if not p or int(p.get("n_done") or 0) == 0:
        return None
    return float(p["accuracy_pct"])


# ---------------------------------------------------------------------------
# Markdown & Discord-Ready Comparison Renderers
# ---------------------------------------------------------------------------

def render_comparison_markdown(
    runs: List[Dict[str, Any]],
    *,
    baseline_idx: int = 0,
    target_idx: Optional[int] = None,
    vram_tiers: Tuple[float, ...] | List[float] = (16.0, 24.0, 32.0),
    title: str = "",
    note: str = "",
) -> str:
    if len(runs) < 2:
        raise ValueError("compare requires at least 2 runs")
    base = runs[baseline_idx]
    if target_idx is None:
        target_idx = len(runs) - 1 if baseline_idx != len(runs) - 1 else 0
    target = runs[target_idx]

    labels = [str(r["meta"].get("label", f"Run {i}")) for i, r in enumerate(runs)]
    base_lbl = labels[baseline_idx]
    tgt_lbl = labels[target_idx]
    hdr_title = title or f"Radiance QuantBench Comparison — {' vs. '.join(labels)}"

    lines: List[str] = [
        f"# {hdr_title}",
        "",
        f"- **Baseline:** `{base_lbl}` | **Primary Comparison:** `{tgt_lbl}` vs. `{base_lbl}` (**TRUE RELATIVE % deltas**: `100 * (cand - base) / base`)",
        "- **Hardware Tier Standard:** 100% weights + runtime headroom + `i8` KV cache for **128K** (Standard) and **min(model_max_ctx, 256K)** (Extended).",
        "",
        "## 1. Quality & Discrimination Pillars",
        "",
    ]

    col_hdr = "| Pillar | " + " | ".join(labels) + f" | {tgt_lbl} vs. {base_lbl} (Rel %) |"
    col_sep = "|---|" + "|".join(["---:"] * len(runs)) + "|---:|"
    lines.append(col_hdr)
    lines.append(col_sep)

    if any(r["meta"].get("kld") is not None for r in runs):
        vals = [f"{r['meta']['kld']:.5f}" if r["meta"].get("kld") is not None else "—" for r in runs]
        d_kld = true_relative_delta_pct(target["meta"].get("kld"), base["meta"].get("kld"))
        lines.append("| **Multi-Domain KLD** *(lower better)* | " + " | ".join(vals) + f" | {format_rel_delta(d_kld)} |")
    if any(r["meta"].get("top1_agree") is not None for r in runs):
        vals = [f"{r['meta']['top1_agree']:.2f}%" if r["meta"].get("top1_agree") is not None else "—" for r in runs]
        d_t1 = true_relative_delta_pct(target["meta"].get("top1_agree"), base["meta"].get("top1_agree"))
        lines.append("| **Top-1 Agreement** | " + " | ".join(vals) + f" | {format_rel_delta(d_t1)} |")

    for pkey, plabel, psub in SCORED_PILLAR_SPECS:
        row_cells: List[str] = []
        base_acc = get_pillar_acc(base, pkey)
        for i, r in enumerate(runs):
            acc = get_pillar_acc(r, pkey)
            if acc is None:
                row_cells.append("pending")
            else:
                pinfo = r["pillars"][pkey]
                cell = f"{acc:.2f}% ({pinfo['n_pass']}/{pinfo['n_total']})"
                if len(runs) > 2 and i != baseline_idx and base_acc is not None:
                    d_i = true_relative_delta_pct(acc, base_acc)
                    cell += f" `{format_rel_delta(d_i, decimals=1)}`"
                row_cells.append(cell)
        d_tgt = true_relative_delta_pct(get_pillar_acc(target, pkey), base_acc)
        lines.append(f"| **{plabel}** {psub} | " + " | ".join(row_cells) + f" | **{format_rel_delta(d_tgt)}** |")

    base_macro = get_macro_accuracy(base)
    macro_cells: List[str] = []
    for i, r in enumerate(runs):
        m = get_macro_accuracy(r)
        if m is None:
            macro_cells.append("—")
        else:
            cell = f"**{m:.2f}%**"
            if len(runs) > 2 and i != baseline_idx and base_macro is not None:
                cell += f" `{format_rel_delta(true_relative_delta_pct(m, base_macro), decimals=2)}`"
            macro_cells.append(cell)
    d_macro = true_relative_delta_pct(get_macro_accuracy(target), base_macro)
    lines.append("| **MACRO AVG (5 Pillars)** | " + " | ".join(macro_cells) + f" | **{format_rel_delta(d_macro)}** |")

    # Paired item-level statistics (McNemar exact test) when per-pillar JSONLs exist
    paired = compute_paired_stats(base, target)
    if paired:
        lines.append("")
        lines.append(f"### Paired Item-Level Statistics (`{tgt_lbl}` vs. `{base_lbl}`)")
        lines.append("")
        lines.append("| Pillar | Shared N | Both Pass | Ref-Only | Cand-Only | Net Δ | McNemar p |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for pkey, plabel, _ in SCORED_PILLAR_SPECS:
            st = paired.get(pkey)
            if not st:
                continue
            lines.append(
                f"| **{plabel}** | {st['n_shared']} | {st['both_pass']} | {st['ref_only']} "
                f"| {st['cand_only']} | {st['net_delta']:+d} | {st['mcnemar_p']:.4f} |"
            )
        if "_overall" in paired:
            ov = paired["_overall"]
            lines.append(
                f"| **TOTAL (Shared Items)** | **{ov['n_shared']}** | **{ov['both_pass']}** "
                f"| **{ov['ref_only']}** | **{ov['cand_only']}** | **{ov['net_delta']:+d}** "
                f"| **{ov['mcnemar_p']:.4f}** |"
            )

    all_ruler_tiers: List[str] = []
    for r in runs:
        bt = ((r.get("pillars") or {}).get("ruler") or {}).get("extra", {}).get("by_tier") or {}
        for t in bt:
            if t not in all_ruler_tiers:
                all_ruler_tiers.append(t)
    if all_ruler_tiers:
        lines.append("")
        lines.append("### RULER Long-Context Tier Breakdown")
        lines.append("")
        lines.append("| Context Tier | " + " | ".join(labels) + f" | {tgt_lbl} vs. {base_lbl} (Rel %) |")
        lines.append(col_sep)
        for tl in all_ruler_tiers:
            tcells: List[str] = []
            b_val = (((base.get("pillars") or {}).get("ruler") or {}).get("extra", {}).get("by_tier") or {}).get(tl, {}).get("pct")
            t_val = (((target.get("pillars") or {}).get("ruler") or {}).get("extra", {}).get("by_tier") or {}).get(tl, {}).get("pct")
            for r in runs:
                info = (((r.get("pillars") or {}).get("ruler") or {}).get("extra", {}).get("by_tier") or {}).get(tl)
                tcells.append(f"{info['pct']:.1f}% ({info['pass']}/{info['n']})" if info else "—")
            lines.append(f"| **RULER {tl}** | " + " | ".join(tcells) + f" | {format_rel_delta(true_relative_delta_pct(t_val, b_val))} |")

    lines.append("")
    lines.append("## 2. Throughput & Health Telemetry")
    lines.append("")
    lines.append("| Metric | " + " | ".join(labels) + f" | {tgt_lbl} vs. {base_lbl} (Rel %) |")
    lines.append(col_sep)

    def _tel_row(name: str, getter: Any, fmt: str, suffix: str = "") -> None:
        vals = [getter(r) for r in runs]
        cells = [f"{fmt.format(v)}{suffix}" if v is not None else "—" for v in vals]
        d = true_relative_delta_pct(vals[target_idx], vals[baseline_idx])
        lines.append(f"| **{name}** | " + " | ".join(cells) + f" | {format_rel_delta(d, decimals=1)} |")

    _tel_row("Live Decode `c=1`", lambda r: (r.get("telemetry") or {}).get("c1_decode_tok_s") or None, "{:.1f}", " tok/s")
    _tel_row("Batched Decode `c=6` (agg)", lambda r: (r.get("telemetry") or {}).get("batch_agg_tok_s") or None, "{:.1f}", " tok/s")
    _tel_row("Median TTFT (`c=1`)", lambda r: (r.get("telemetry") or {}).get("c1_ttft_ms") or None, "{:.0f}", " ms")
    _tel_row("Avg Output Tokens", lambda r: (r.get("health") or {}).get("avg_output_tokens") or None, "{:.1f}", " tok")
    _tel_row("Loop Rate", lambda r: (r.get("health") or {}).get("loop_rate_pct"), "{:.2f}", "%")
    _tel_row("Truncation Rate", lambda r: (r.get("health") or {}).get("trunc_rate_pct"), "{:.2f}", "%")

    if any("prose" in (r.get("pillars") or {}) for r in runs):
        _tel_row(
            "Prose Distinct-3 Richness",
            lambda r: (((r.get("pillars") or {}).get("prose") or {}).get("extra") or {}).get("avg_distinct_3"),
            "{:.4f}",
            "",
        )

    lines.append("")
    lines.append("## 3. Hardware Tier Context Fit (`i8` KV Cache)")
    lines.append("")
    lines.append("| VRAM Tier / Spec | " + " | ".join(labels) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(runs)) + "|")

    w_cells = [f"{r['meta']['weights_gb']:.2f} GB" if r["meta"].get("weights_gb") is not None else "—" for r in runs]
    kv_cells = [f"{r['meta']['kv_gb_per_128k']:.2f} GB" if r["meta"].get("kv_gb_per_128k") is not None else "—" for r in runs]
    lines.append("| **Weights Footprint** | " + " | ".join(w_cells) + " |")
    lines.append("| **`i8` KV Cache / 128K** | " + " | ".join(kv_cells) + " |")

    for tgb in vram_tiers:
        t_cells: List[str] = []
        for r in runs:
            meta = r["meta"]
            fit = compute_vram_tier_fit(
                tier_gb=tgb,
                weights_gb=meta.get("weights_gb"),
                kv_gb_per_128k=meta.get("kv_gb_per_128k"),
                runtime_overhead_gb=float(meta.get("runtime_overhead_gb") or 1.5),
                model_max_ctx=int(meta.get("model_max_ctx") or 262144),
                vram_128k_measured_gb=meta.get("vram_128k_gb"),
            )
            if not fit["known"]:
                t_cells.append("n/a")
            elif fit["status"] == "oom":
                t_cells.append(f"OOM ({fit['free_at_128k_gb']:+.1f} GB @ 128K)")
            else:
                tag = "256K OK" if fit["fits_ext"] else ("128K OK" if fit["fits_128k"] else "<128K")
                t_cells.append(f"{fit['free_at_128k_gb']:+.1f} GB free @ 128K · max **{fit['max_ctx_label']}** ({tag})")
        lines.append(f"| **{int(tgb)} GB Tier** | " + " | ".join(t_cells) + " |")

    if note:
        lines.append("")
        lines.append(f"> **Note:** {note}")
    lines.append("")
    return "\n".join(lines)


def render_discord_summary(
    runs: List[Dict[str, Any]],
    *,
    baseline_idx: int = 0,
    target_idx: Optional[int] = None,
    title: str = "",
) -> str:
    """Render a compact monospaced Discord-ready comparison block."""
    base = runs[baseline_idx]
    if target_idx is None:
        target_idx = len(runs) - 1 if baseline_idx != len(runs) - 1 else 0
    target = runs[target_idx]
    labels = [str(r["meta"].get("label", f"Run {i}")) for i, r in enumerate(runs)]
    hdr = title or f"Radiance QuantBench: {' vs '.join(labels)}"

    col_w = max(12, max(len(x) for x in labels) + 2)
    rows: List[str] = [f"**{hdr}**", "```"]
    header = f"{'Pillar':<19}" + "".join(f"{lbl:>{col_w}}" for lbl in labels) + f"{'Rel Δ':>10}"
    rows.append(header)
    rows.append("-" * len(header))

    for pkey, plabel, _ in SCORED_PILLAR_SPECS:
        vals = [get_pillar_acc(r, pkey) for r in runs]
        d = true_relative_delta_pct(vals[target_idx], vals[baseline_idx])
        cells = "".join(f"{(f'{v:.2f}%' if v is not None else '—'):>{col_w}}" for v in vals)
        rows.append(f"{plabel:<19}{cells}{format_rel_delta(d, decimals=2):>10}")

    macros = [get_macro_accuracy(r) for r in runs]
    dm = true_relative_delta_pct(macros[target_idx], macros[baseline_idx])
    mcells = "".join(f"{(f'{v:.2f}%' if v is not None else '—'):>{col_w}}" for v in macros)
    rows.append("-" * len(header))
    rows.append(f"{'MACRO AVG':<19}{mcells}{format_rel_delta(dm, decimals=2):>10}")

    c1s = [(r.get("telemetry") or {}).get("c1_decode_tok_s") or None for r in runs]
    if any(v is not None for v in c1s):
        dc1 = true_relative_delta_pct(c1s[target_idx], c1s[baseline_idx])
        c1cells = "".join(f"{(f'{v:.1f} t/s' if v is not None else '—'):>{col_w}}" for v in c1s)
        rows.append(f"{'Decode c=1':<19}{c1cells}{format_rel_delta(dc1, decimals=1):>10}")

    loops = [(r.get("health") or {}).get("loop_rate_pct") for r in runs]
    if any(v is not None for v in loops):
        lcells = "".join(f"{(f'{v:.2f}%' if v is not None else '—'):>{col_w}}" for v in loops)
        rows.append(f"{'Loop Rate':<19}{lcells}{'':>10}")

    rows.append("```")
    return "\n".join(rows) + "\n"


# ---------------------------------------------------------------------------
# Publication-Ready Clean White-Card PNG Renderer
# ---------------------------------------------------------------------------

def _load_font(candidates: List[str], size: int) -> Any:
    for p in candidates:
        if pathlib.Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _text_size(draw: Any, text: str, font: Any) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _draw_pill(
    draw: Any,
    cx: float,
    cy: float,
    text: str,
    font: Any,
    *,
    bg: str,
    fg: str,
    pad_x: int = 16,
    pad_y: int = 7,
    radius: int = 10,
    min_w: int = 0,
) -> Tuple[int, int, int, int]:
    tw, th = _text_size(draw, text, font)
    w = max(min_w, tw + 2 * pad_x)
    h = th + 2 * pad_y
    x0 = int(round(cx - w / 2))
    y0 = int(round(cy - h / 2))
    x1 = x0 + w
    y1 = y0 + h
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=bg)
    tx = x0 + (w - tw) / 2
    ty = y0 + (h - th) / 2 - 2
    draw.text((tx, ty), text, font=font, fill=fg)
    return x0, y0, x1, y1


def _delta_pill_colors(delta: Optional[float], *, lower_is_better: bool = False) -> Tuple[str, str]:
    if delta is None:
        return "#F1F5F9", "#64748B"
    eff = -delta if lower_is_better else delta
    if eff >= 0.5:
        return "#DCFCE7", "#15803D"
    if eff <= -0.5:
        return "#FEE2E2", "#B91C1C"
    return "#EFF6FF", "#1D4ED8"


def render_comparison_png(
    runs: List[Dict[str, Any]],
    out_path: pathlib.Path,
    *,
    baseline_idx: int = 0,
    target_idx: Optional[int] = None,
    vram_tiers: Tuple[float, ...] | List[float] = (16.0, 24.0, 32.0),
    title: str = "",
    subtitle: str = "",
    note: str = "",
) -> pathlib.Path:
    """Render a crisp, high-DPI white-card PNG scorecard."""
    if Image is None:
        raise RuntimeError("Pillow is required for --out-png. Install `pillow`.")
    if len(runs) < 2:
        raise ValueError("render_comparison_png requires at least 2 runs")
    base = runs[baseline_idx]
    if target_idx is None:
        target_idx = len(runs) - 1 if baseline_idx != len(runs) - 1 else 0
    target = runs[target_idx]

    labels = [str(r["meta"].get("label", f"Run {i}")) for i, r in enumerate(runs)]
    base_lbl = labels[baseline_idx]
    tgt_lbl = labels[target_idx]

    rows_spec: List[Dict[str, Any]] = []

    macro_parts = []
    for lbl, r in zip(labels, runs):
        m = get_macro_accuracy(r)
        if m is not None:
            macro_parts.append(f"{lbl}: {m:.2f}%")
    sec1_title = "QUALITY & DISCRIMINATION PILLARS"
    if macro_parts:
        sec1_title += "  —  MACRO AVG: " + " | ".join(macro_parts)
    rows_spec.append({"kind": "section", "text": sec1_title})

    if any(r["meta"].get("kld") is not None for r in runs):
        vals = []
        for i, r in enumerate(runs):
            k = r["meta"].get("kld")
            t1 = r["meta"].get("top1_agree")
            vals.append(
                {
                    "text": f"{k:.4f}" if k is not None else "—",
                    "sub": f"T1 {t1:.1f}%" if t1 is not None else "",
                    "bg": "#EFF6FF" if i == baseline_idx else "#F1F5F9",
                    "fg": "#1D4ED8" if i == baseline_idx else "#0F172A",
                }
            )
        dk = true_relative_delta_pct(target["meta"].get("kld"), base["meta"].get("kld"))
        rows_spec.append(
            {
                "kind": "metric",
                "label": "Multi-Domain KLD",
                "sub": "(lower is better)",
                "cells": vals,
                "delta": dk,
                "delta_text": format_rel_delta(dk, decimals=1),
                "lower_is_better": True,
            }
        )

    for pkey, plabel, psub in SCORED_PILLAR_SPECS:
        base_acc = get_pillar_acc(base, pkey)
        tgt_acc = get_pillar_acc(target, pkey)
        best_acc = max((a for a in (get_pillar_acc(r, pkey) for r in runs) if a is not None), default=None)
        cells = []
        for i, r in enumerate(runs):
            acc = get_pillar_acc(r, pkey)
            if acc is None:
                cells.append({"text": "pending", "sub": "", "bg": "#FEF3C7", "fg": "#B45309"})
            else:
                pinfo = r["pillars"][pkey]
                sub_txt = ""
                if pkey == "ruler":
                    bt = (pinfo.get("extra") or {}).get("by_tier") or {}
                    hi_k = list(bt.keys())[-1] if bt else ""
                    if hi_k:
                        sub_txt = f"{hi_k}: {bt[hi_k]['pct']:.0f}%"
                elif pinfo.get("loops"):
                    sub_txt = f"{pinfo['loops']} lp"
                elif pinfo.get("avg_completion_tokens"):
                    sub_txt = f"{int(round(pinfo['avg_completion_tokens']))} tok"
                is_best = best_acc is not None and abs(acc - best_acc) < 0.01 and len(runs) >= 2
                if i == baseline_idx:
                    bg, fg = ("#EFF6FF", "#1D4ED8")
                elif is_best:
                    bg, fg = ("#DCFCE7", "#15803D")
                elif base_acc is not None and acc < base_acc - 1.5:
                    bg, fg = ("#FEE2E2", "#B91C1C")
                else:
                    bg, fg = ("#F1F5F9", "#0F172A")
                cells.append({"text": f"{acc:.2f}%", "sub": sub_txt, "bg": bg, "fg": fg})
        d = true_relative_delta_pct(tgt_acc, base_acc)
        rows_spec.append(
            {
                "kind": "metric",
                "label": plabel,
                "sub": psub,
                "cells": cells,
                "delta": d,
                "delta_text": format_rel_delta(d, decimals=2),
                "lower_is_better": False,
            }
        )

    b_mac = get_macro_accuracy(base)
    t_mac = get_macro_accuracy(target)
    best_mac = max((m for m in (get_macro_accuracy(r) for r in runs) if m is not None), default=None)
    mac_cells = []
    for i, r in enumerate(runs):
        m = get_macro_accuracy(r)
        if m is None:
            mac_cells.append({"text": "—", "sub": "", "bg": "#F1F5F9", "fg": "#64748B"})
        else:
            is_best = best_mac is not None and abs(m - best_mac) < 0.01
            bg, fg = ("#EFF6FF", "#1D4ED8") if i == baseline_idx else (("#DCFCE7", "#15803D") if is_best else ("#F1F5F9", "#0F172A"))
            mac_cells.append({"text": f"{m:.2f}%", "sub": "", "bg": bg, "fg": fg})
    d_mac = true_relative_delta_pct(t_mac, b_mac)
    rows_spec.append(
        {
            "kind": "metric",
            "label": "Macro Average",
            "sub": "(5 scored pillars)",
            "cells": mac_cells,
            "delta": d_mac,
            "delta_text": format_rel_delta(d_mac, decimals=2),
            "lower_is_better": False,
            "highlight_row": True,
        }
    )

    rows_spec.append({"kind": "section", "text": "THROUGHPUT & HEALTH TELEMETRY (100% NATIVE RADIANCE)"})

    tel_defs = [
        ("Live Decode (c=1)", "(single-stream tok/s)", lambda r: (r.get("telemetry") or {}).get("c1_decode_tok_s") or None, "{:.1f} t/s", False),
        ("Batched Decode (c=6)", "(aggregate tok/s)", lambda r: (r.get("telemetry") or {}).get("batch_agg_tok_s") or None, "{:.1f} t/s", False),
        ("Loop / Trunc Rate", "(across all tasks)", lambda r: (r.get("health") or {}).get("loop_rate_pct"), "{:.2f}%", True),
        ("Avg Output Tokens", "(verbosity check)", lambda r: (r.get("health") or {}).get("avg_output_tokens") or None, "{:.0f} tok", True),
    ]
    for m_lbl, m_sub, fn, fmt_s, low_better in tel_defs:
        vals_raw = [fn(r) for r in runs]
        cells = []
        for i, (r, v) in enumerate(zip(runs, vals_raw)):
            if v is None:
                cells.append({"text": "—", "sub": "", "bg": "#F1F5F9", "fg": "#64748B"})
            else:
                sub_s = ""
                if m_lbl == "Loop / Trunc Rate":
                    tr = (r.get("health") or {}).get("trunc_rate_pct")
                    if tr is not None:
                        sub_s = f"tr {tr:.1f}%"
                elif m_lbl == "Live Decode (c=1)":
                    ttft = (r.get("telemetry") or {}).get("c1_ttft_ms")
                    if ttft:
                        sub_s = f"{ttft:.0f}ms"
                bg, fg = ("#EFF6FF", "#1D4ED8") if i == baseline_idx else ("#F1F5F9", "#0F172A")
                cells.append({"text": fmt_s.format(v), "sub": sub_s, "bg": bg, "fg": fg})
        d = true_relative_delta_pct(vals_raw[target_idx], vals_raw[baseline_idx])
        rows_spec.append(
            {
                "kind": "metric",
                "label": m_lbl,
                "sub": m_sub,
                "cells": cells,
                "delta": d,
                "delta_text": format_rel_delta(d, decimals=1),
                "lower_is_better": low_better,
            }
        )

    has_vram = any(r["meta"].get("weights_gb") is not None or r["meta"].get("vram_128k_gb") is not None for r in runs)
    if has_vram:
        tiers_str = " / ".join(f"{int(t)} GB" for t in vram_tiers)
        rows_spec.append({"kind": "section", "text": f"HARDWARE TIER CONTEXT FIT — i8 KV ({tiers_str})"})
        for tgb in vram_tiers:
            cells = []
            fits_list = []
            for r in runs:
                meta = r["meta"]
                fit = compute_vram_tier_fit(
                    tier_gb=tgb,
                    weights_gb=meta.get("weights_gb"),
                    kv_gb_per_128k=meta.get("kv_gb_per_128k"),
                    runtime_overhead_gb=float(meta.get("runtime_overhead_gb") or 1.5),
                    model_max_ctx=int(meta.get("model_max_ctx") or 262144),
                    vram_128k_measured_gb=meta.get("vram_128k_gb"),
                )
                fits_list.append(fit)
                if not fit["known"]:
                    cells.append({"text": "n/a", "sub": "", "bg": "#F1F5F9", "fg": "#64748B"})
                elif fit["status"] == "ext_ok":
                    cells.append({"text": f"{fit['max_ctx_label']} OK", "sub": f"{fit['free_at_128k_gb']:+.1f}G", "bg": "#DCFCE7", "fg": "#15803D"})
                elif fit["status"] == "std_ok":
                    cells.append({"text": f"{fit['max_ctx_label']} OK", "sub": f"{fit['free_at_128k_gb']:+.1f}G", "bg": "#EFF6FF", "fg": "#1D4ED8"})
                elif fit["status"] == "sub_128k":
                    cells.append({"text": f"max {fit['max_ctx_label']}", "sub": "<128K", "bg": "#FEF3C7", "fg": "#B45309"})
                else:
                    cells.append({"text": "OOM", "sub": f"{fit['free_at_128k_gb']:+.1f}G", "bg": "#FEE2E2", "fg": "#B91C1C"})
            t_fit = fits_list[target_idx]
            b_fit = fits_list[baseline_idx]
            if t_fit["known"] and b_fit["known"]:
                dfree = round(t_fit["free_at_128k_gb"] - b_fit["free_at_128k_gb"], 2)
                delta_txt = f"{dfree:+.1f} GB free"
                d_bg, d_fg = ("#DCFCE7", "#15803D") if dfree >= 0.5 else (("#FEE2E2", "#B91C1C") if dfree <= -0.5 else ("#EFF6FF", "#1D4ED8"))
            else:
                delta_txt, d_bg, d_fg = "—", "#F1F5F9", "#64748B"
            rows_spec.append(
                {
                    "kind": "vram",
                    "label": f"{int(tgb)} GB GPU Tier",
                    "sub": "(free @ 128K · max ctx)",
                    "cells": cells,
                    "delta_text": delta_txt,
                    "delta_bg": d_bg,
                    "delta_fg": d_fg,
                }
            )

    n_runs = len(runs)
    outer_pad = 36
    card_pad_x = 44
    col_task_w = 420
    col_run_w = max(280, min(360, int(1120 / max(2, n_runs))))
    col_delta_w = 340
    card_w = card_pad_x * 2 + col_task_w + n_runs * col_run_w + col_delta_w
    img_w = card_w + outer_pad * 2

    hdr_h = 122
    col_hdr_h = 98
    sec_h = 52
    row_h = 74
    footer_h = 104

    body_h = sum(sec_h if r["kind"] == "section" else row_h for r in rows_spec)
    card_h = hdr_h + col_hdr_h + body_h + footer_h
    img_h = card_h + outer_pad * 2

    img = Image.new("RGB", (img_w, img_h), "#F8FAFC")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(_FONT_CANDIDATES_BOLD, 34)
    f_sub = _load_font(_FONT_CANDIDATES_REG, 19)
    f_col_hdr = _load_font(_FONT_CANDIDATES_BOLD, 21)
    f_col_sub = _load_font(_FONT_CANDIDATES_REG, 16)
    f_sec = _load_font(_FONT_CANDIDATES_BOLD, 16)
    f_row_lbl = _load_font(_FONT_CANDIDATES_BOLD, 21)
    f_row_sub = _load_font(_FONT_CANDIDATES_ITALIC, 18)
    f_pill = _load_font(_FONT_CANDIDATES_BOLD, 20)
    f_pill_sm = _load_font(_FONT_CANDIDATES_BOLD, 15)
    f_tiny = _load_font(_FONT_CANDIDATES_REG, 16)
    f_foot_b = _load_font(_FONT_CANDIDATES_BOLD, 16)
    f_foot = _load_font(_FONT_CANDIDATES_REG, 16)

    cx0, cy0 = outer_pad, outer_pad
    cx1, cy1 = outer_pad + card_w, outer_pad + card_h
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=22, fill="#FFFFFF", outline="#E2E8F0", width=2)

    main_title = title or f"Radiance QuantBench — {' vs. '.join(labels)}"
    right_sub = subtitle or "True relative % deltas  ·  100% Native Radiance  ·  i8 KV Targets (128K / 256K)"
    draw.text((cx0 + card_pad_x, cy0 + 42), main_title, font=f_title, fill="#0F172A")
    rw, _ = _text_size(draw, right_sub, f_sub)
    if cx0 + card_pad_x + _text_size(draw, main_title, f_title)[0] + 30 < cx1 - card_pad_x - rw:
        draw.text((cx1 - card_pad_x - rw, cy0 + 50), right_sub, font=f_sub, fill="#64748B")
    else:
        draw.text((cx0 + card_pad_x, cy0 + 84), right_sub, font=f_sub, fill="#64748B")

    y = cy0 + hdr_h
    draw.line([(cx0 + 1, y), (cx1 - 1, y)], fill="#E2E8F0", width=2)

    x_task = cx0 + card_pad_x
    run_centers = [x_task + col_task_w + int((i + 0.5) * col_run_w) for i in range(n_runs)]
    delta_center = x_task + col_task_w + n_runs * col_run_w + int(0.5 * col_delta_w)

    draw.text((x_task, y + 34), "Pillar / Metric", font=f_col_hdr, fill="#0F172A")
    for i, r in enumerate(runs):
        lbl = labels[i]
        lw, _ = _text_size(draw, lbl, f_col_hdr)
        draw.text((run_centers[i] - lw / 2, y + 18), lbl, font=f_col_hdr, fill="#0F172A")
        meta = r["meta"]
        cv = str(meta.get("control_vector") or "omit")
        w_gb = meta.get("weights_gb")
        is_stock = cv.lower() in ("off", "false", "0", "none", "omit", "server")
        badge_txt = "stock" if is_stock else f"cv:{cv}"
        b_bg, b_fg = ("#EFF6FF", "#1D4ED8") if is_stock else ("#DCFCE7", "#15803D")
        extra_s = f" {w_gb:.1f} GB" if w_gb is not None else f" ({meta.get('reasoning_effort', 'default')})"
        bw, _ = _text_size(draw, badge_txt, f_pill_sm)
        ew, _ = _text_size(draw, extra_s, f_col_sub)
        tot_w = (bw + 22) + ew + 4
        bx = run_centers[i] - tot_w / 2 + (bw + 22) / 2
        _, _, px1, _ = _draw_pill(draw, bx, y + 66, badge_txt, f_pill_sm, bg=b_bg, fg=b_fg, pad_x=11, pad_y=4, radius=7)
        draw.text((px1 + 6, y + 56), extra_s, font=f_col_sub, fill="#64748B")

    short_tgt = tgt_lbl.split("(")[0].strip()
    short_base = base_lbl.split("(")[0].strip()
    dl_hdr = f"{tgt_lbl} vs. {base_lbl}"
    if _text_size(draw, dl_hdr, f_col_hdr)[0] > col_delta_w - 20:
        dl_hdr = f"{short_tgt} vs. {short_base}"
    if _text_size(draw, dl_hdr, f_col_hdr)[0] > col_delta_w - 20:
        dl_hdr = "Cand vs. Base"
    dw, _ = _text_size(draw, dl_hdr, f_col_hdr)
    draw.text((delta_center - dw / 2, y + 18), dl_hdr, font=f_col_hdr, fill="#0F172A")
    dsub = "(True Rel %)"
    dsw, _ = _text_size(draw, dsub, f_col_sub)
    draw.text((delta_center - dsw / 2, y + 56), dsub, font=f_col_sub, fill="#64748B")

    y += col_hdr_h
    draw.line([(cx0 + 1, y), (cx1 - 1, y)], fill="#E2E8F0", width=2)

    for rspec in rows_spec:
        kind = rspec["kind"]
        if kind == "section":
            draw.rectangle([cx0 + 1, y, cx1 - 1, y + sec_h], fill="#F8FAFC")
            draw.text((x_task, y + 16), rspec["text"], font=f_sec, fill="#475569")
            y += sec_h
            draw.line([(cx0 + 1, y), (cx1 - 1, y)], fill="#EEF2F6", width=1)
            continue

        if rspec.get("highlight_row"):
            draw.rectangle([cx0 + 1, y, cx1 - 1, y + row_h], fill="#FAFCFF")

        ry_mid = y + row_h / 2
        lw, lh = _text_size(draw, rspec["label"], f_row_lbl)
        draw.text((x_task, ry_mid - lh / 2 - 2), rspec["label"], font=f_row_lbl, fill="#0F172A")
        if rspec.get("sub"):
            draw.text((x_task + lw + 10, ry_mid - lh / 2), rspec["sub"], font=f_row_sub, fill="#64748B")

        for i, cell in enumerate(rspec["cells"]):
            sub_t = cell.get("sub") or ""
            if sub_t:
                pw = _text_size(draw, cell["text"], f_pill)[0] + 32
                sw = _text_size(draw, f"· {sub_t}", f_tiny)[0]
                tot = pw + 8 + sw
                pill_cx = run_centers[i] - tot / 2 + pw / 2
                _, _, px1, _ = _draw_pill(
                    draw, pill_cx, ry_mid, cell["text"], f_pill, bg=cell["bg"], fg=cell["fg"], pad_x=16, pad_y=7, radius=10
                )
                draw.text((px1 + 8, ry_mid - 10), f"· {sub_t}", font=f_tiny, fill="#64748B")
            else:
                _draw_pill(
                    draw, run_centers[i], ry_mid, cell["text"], f_pill, bg=cell["bg"], fg=cell["fg"], pad_x=18, pad_y=7, radius=10, min_w=108
                )

        if kind == "vram":
            d_bg, d_fg = rspec["delta_bg"], rspec["delta_fg"]
        else:
            d_bg, d_fg = _delta_pill_colors(rspec["delta"], lower_is_better=bool(rspec.get("lower_is_better")))
        _draw_pill(
            draw,
            delta_center,
            ry_mid,
            rspec["delta_text"],
            f_pill,
            bg=d_bg,
            fg=d_fg,
            pad_x=18,
            pad_y=7,
            radius=10,
            min_w=120,
        )

        y += row_h
        draw.line([(cx0 + 1, y), (cx1 - 1, y)], fill="#F1F5F9", width=2)

    draw.line([(cx0 + 1, y), (cx1 - 1, y)], fill="#E2E8F0", width=2)
    foot1_prefix = "Methodology: "
    foot1_body = (
        note
        or "All deltas are TRUE RELATIVE % (100 * (cand - base) / base). BFCL (400), BigCodeBench-Hard (148), AIME 24+25 (60), IFBench (300 OOD), RULER (24 probes, seed=42)."
    )
    fw, _ = _text_size(draw, foot1_prefix, f_foot_b)
    draw.text((x_task, y + 24), foot1_prefix, font=f_foot_b, fill="#334155")
    draw.text((x_task + fw, y + 24), foot1_body, font=f_foot, fill="#475569")

    foot2 = "Hardware Tier Context Targets: 100% weights + runtime headroom + i8 KV cache at 128K (Standard Floor) and min(model_max_ctx, 256K) (Extended Target)."
    draw.text((x_task, y + 56), foot2, font=f_foot, fill="#64748B")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    return out_path


# ---------------------------------------------------------------------------
# CLI Entrypoint (Supports Positional Runs AND `--ref` / `--cand`)
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="radiance-quantbench compare",
        description="Compare 2+ Radiance QuantBench Runs (Markdown, Paired Stats, Discord Summary & White-Card PNG)",
    )
    ap.add_argument("runs", nargs="*", help="2+ QuantBench output directories or quantbench_summary.json files")
    ap.add_argument("--ref", default="", help="Reference / baseline run directory or summary JSON (sets baseline index 0)")
    ap.add_argument("--cand", nargs="+", action="extend", default=[], help="One or more candidate run directories or summary JSONs")
    ap.add_argument("--baseline", type=int, default=0, help="0-based index of baseline run (default 0)")
    ap.add_argument("--target", type=int, default=None, help="0-based index of primary comparison run (default last)")
    ap.add_argument("--vram-tiers", default="16,24,32", help="Comma-separated GPU VRAM tiers in GB (default 16,24,32)")
    ap.add_argument("--kld", action="append", default=[], help="Optional KLD override: '<label_or_idx>=<float>'")
    ap.add_argument("--top1-agree", action="append", default=[], help="Optional Top-1 agree %% override: '<label_or_idx>=<float>'")
    ap.add_argument("--weights-gb", action="append", default=[], help="Optional weights GB override: '<label_or_idx>=<float>'")
    ap.add_argument("--kv-128k-gb", action="append", default=[], help="Optional i8 KV GB/128K override: '<label_or_idx>=<float>'")
    ap.add_argument("--runtime-overhead-gb", type=float, default=1.5, help="Default runtime overhead GB (default 1.5)")
    ap.add_argument("--title", default="", help="Scorecard title")
    ap.add_argument("--subtitle", default="", help="Scorecard right-aligned subtitle")
    ap.add_argument("--note", default="", help="Footer note")
    ap.add_argument("--discord", action="store_true", help="Also emit a compact Discord-ready fenced table")
    ap.add_argument("--out-md", default="", help="Output Markdown path")
    ap.add_argument("--out-png", default="", help="Output PNG scorecard path")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    run_paths: List[str] = []
    baseline_idx = args.baseline
    if args.ref:
        run_paths.append(args.ref)
        baseline_idx = 0
    if args.cand:
        run_paths.extend(args.cand)
    if args.runs:
        run_paths.extend(args.runs)

    if len(run_paths) < 2:
        raise SystemExit(
            "Please provide at least 2 QuantBench run directories or summary JSON files "
            "(either positionally or via `--ref <dir> --cand <dir1> [dir2 ...]`)."
        )

    runs = [load_run_summary(p) for p in run_paths]
    apply_overrides(
        runs,
        kld_map=_parse_kv_floats(args.kld),
        top1_map=_parse_kv_floats(args.top1_agree),
        weights_map=_parse_kv_floats(args.weights_gb),
        kv_128k_map=_parse_kv_floats(args.kv_128k_gb),
        overhead_default=args.runtime_overhead_gb,
    )
    vram_tiers = [float(x.strip()) for x in args.vram_tiers.split(",") if x.strip()]

    md = render_comparison_markdown(
        runs,
        baseline_idx=baseline_idx,
        target_idx=args.target,
        vram_tiers=vram_tiers,
        title=args.title,
        note=args.note,
    )
    print(md)
    if args.discord:
        print(
            render_discord_summary(
                runs,
                baseline_idx=baseline_idx,
                target_idx=args.target,
                title=args.title,
            )
        )
    if args.out_md:
        p_md = pathlib.Path(args.out_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(md, encoding="utf-8")
        print(f"[radiance-quantbench compare] Wrote Markdown report: {p_md}")
    if args.out_png:
        p_png = render_comparison_png(
            runs,
            pathlib.Path(args.out_png),
            baseline_idx=baseline_idx,
            target_idx=args.target,
            vram_tiers=vram_tiers,
            title=args.title,
            subtitle=args.subtitle,
            note=args.note,
        )
        print(f"[radiance-quantbench compare] Wrote PNG scorecard: {p_png}")
