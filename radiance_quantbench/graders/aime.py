"""Exact AIME 0..999 integer answer extractor and grader."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple


def normalize_aime_int(raw: str) -> Optional[int]:
    """Parse an AIME integer answer in [0, 999] cleanly (handles leading zeros, LaTeX wrappers)."""
    s = (raw or "").strip()
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
    s = s.replace(",", "").replace("$", "").strip()
    m = re.fullmatch(r"[+-]?(\d+)", s)
    if not m:
        return None
    val = int(s)
    if 0 <= val <= 999:
        return val
    return None


def _extract_balanced_boxed(text: str) -> List[str]:
    """Extract all `\\boxed{...}` contents supporting nested braces."""
    out: List[str] = []
    idx = 0
    needle = "\\boxed{"
    while True:
        pos = text.find(needle, idx)
        if pos < 0:
            break
        start = pos + len(needle)
        depth = 1
        j = start
        while j < len(text) and depth > 0:
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        if depth == 0:
            out.append(text[start : j - 1])
        idx = j
    return out


def extract_aime_answer(text: str) -> Optional[int]:
    t = (text or "").strip()
    if not t:
        return None
    # 1. Prefer last \boxed{...}
    for cand in reversed(_extract_balanced_boxed(t)):
        val = normalize_aime_int(cand)
        if val is not None:
            return val
    # 2. Explicit "final answer is N" / "Answer: N"
    for pat in (
        r"(?i)(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*\$?\s*(\d{1,3})\s*\$?\b",
        r"(?i)####\s*(\d{1,3})\b",
    ):
        matches = re.findall(pat, t)
        for m in reversed(matches):
            val = normalize_aime_int(m)
            if val is not None:
                return val
    # 3. Last standalone 1..3-digit integer in final 120 chars
    tail = t[-120:]
    nums = re.findall(r"\b(\d{1,3})\b", tail)
    for m in reversed(nums):
        val = normalize_aime_int(m)
        if val is not None:
            return val
    return None


def grade_aime_item(content: str, gold: str) -> Tuple[bool, Optional[int], Optional[int]]:
    g = normalize_aime_int(gold)
    p = extract_aime_answer(content)
    return (p is not None and g is not None and p == g), p, g
