"""Isolated subprocess / Docker unittest grader for BigCodeBench-Hard (148 items)."""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional, Tuple


def extract_python_block(txt: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt or "", flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return (txt or "").strip()


def extract_bcb_code(content: str) -> str:
    """Extract Python code while preserving leading indentation on body-only completions."""
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\n(.*?)```",
        content or "",
        flags=re.DOTALL | re.IGNORECASE,
    )
    if blocks:
        # Prefer the last non-empty fenced python block (standard for reasoning + final answer)
        for b in reversed(blocks):
            if b.strip():
                return b.rstrip()
    return extract_python_block(content)


def _resolve_nltk_data_dir(python_bin: str) -> Optional[str]:
    env_nd = os.environ.get("NLTK_DATA", "").strip()
    if env_nd and pathlib.Path(env_nd).is_dir():
        return env_nd
    candidates = [
        pathlib.Path(python_bin).resolve().parent.parent / "share" / "nltk_data",
        pathlib.Path("/usr/local/share/nltk_data"),
        pathlib.Path("/usr/share/nltk_data"),
        pathlib.Path.home() / "nltk_data",
    ]
    for cand in candidates:
        if cand.is_dir():
            return str(cand)
    return None


def grade_bcb_hard_item(
    row: Dict[str, Any],
    content: str,
    *,
    grader_mode: str = "local",
    python_bin: Optional[str] = None,
    timeout_s: float = 60.0,
) -> Tuple[bool, str]:
    """Execute BigCodeBench-Hard unittest suite inside an isolated temporary directory."""
    code = extract_bcb_code(content)
    if not code.strip():
        return False, "empty_code"

    ep = str(row.get("entry_point") or "task_func")
    code_prompt = str(row.get("code_prompt") or "")
    # If model output is only the function body or lacks imports from code_prompt, assemble cleanly
    if f"def {ep}" not in code and code_prompt:
        first_nonempty = next((ln for ln in code.splitlines() if ln.strip()), "")
        if first_nonempty and not first_nonempty[0].isspace():
            code = "\n".join(("    " + ln) if ln.strip() else ln for ln in code.splitlines())
        full_code = code_prompt + "\n" + code
    else:
        full_code = code

    test_src = str(row["test"])
    script = (
        "import os, sys, unittest\n"
        "os.environ['MPLBACKEND'] = 'Agg'\n"
        "for _a, _t in (('assertEquals','assertEqual'),('assertNotEquals','assertNotEqual'),"
        "('assertAlmostEquals','assertAlmostEqual'),('assertNotAlmostEquals','assertNotAlmostEqual'),"
        "('assertRegexpMatches','assertRegex'),('assertNotRegexpMatches','assertNotRegex'),"
        "('failUnless','assertTrue'),('failIf','assertFalse'),('failUnlessEqual','assertEqual'),"
        "('failIfEqual','assertNotEqual'),('failUnlessRaises','assertRaises')):\n"
        "    if not hasattr(unittest.TestCase, _a):\n"
        "        setattr(unittest.TestCase, _a, getattr(unittest.TestCase, _t))\n"
        f"{full_code}\n\n"
        f"{test_src}\n\n"
        "if __name__ == '__main__':\n"
        "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCases)\n"
        "    res = unittest.TextTestRunner(verbosity=0).run(suite)\n"
        "    sys.exit(0 if res.wasSuccessful() and res.testsRun > 0 else 1)\n"
    )

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="bcb_hard_"))
    try:
        script_path = tmp_dir / "test_solution.py"
        script_path.write_text(script, encoding="utf-8")
        if grader_mode == "docker":
            cmd = [
                "docker", "run", "--rm", "--network", "none",
                "--pids-limit", "128", "--memory", "4g", "--cpus", "2",
                "--user", "65534:65534",
                "-e", "MPLBACKEND=Agg", "-e", "HOME=/tmp",
                "-v", f"{tmp_dir}:/work:rw",
                "-w", "/work",
                "python:3.12-slim",
                "python3", "/work/test_solution.py",
            ]
        else:
            py = python_bin or sys.executable
            cmd = [py, "-I", str(script_path)]

        env = dict(os.environ)
        env["MPLBACKEND"] = "Agg"
        env["TZ"] = "UTC"
        env["HOME"] = str(tmp_dir)
        env["TMPDIR"] = str(tmp_dir)
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        if grader_mode != "docker":
            nltk_dir = _resolve_nltk_data_dir(py)
            if nltk_dir:
                env["NLTK_DATA"] = nltk_dir
        proc = subprocess.run(
            cmd,
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        if proc.returncode == 0:
            return True, ""
        err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        return False, err[-320:] if err else f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout_s}s"
    except Exception as exc:
        return False, repr(exc)[:300]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
