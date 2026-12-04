"""CPU-Only Unit, Grader, CLI & Mock E2E Tests for Radiance QuantBench.

Zero GPU touches, zero external network calls. Uses an ephemeral local
mock HTTP SSE server (127.0.0.1:0) for end-to-end runner, resume, and compare tests.
"""

from __future__ import annotations

import ast
import http.server
import json
import pathlib
import socketserver
import tempfile
import threading
import time
from typing import Any, Dict

from PIL import Image

from radiance_quantbench import cli, compare as cq, datasets as ds, runner as rq
from radiance_quantbench.graders import aime, bcb_hard, bfcl, ifbench


# ---------------------------------------------------------------------------
# 1. Bundled Dataset Manifest & URL / Payload Ergonomics
# ---------------------------------------------------------------------------

def test_manifest_and_url_normalization() -> None:
    manifest = ds.verify_data_manifest()
    assert len(manifest["files"]) == 5

    assert rq.normalize_base_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1"
    assert rq.normalize_base_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000/v1"
    assert rq.normalize_base_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1"
    assert rq.normalize_base_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/v1"

    # Default control_vector="omit" & reasoning_effort="default" omit extension keys
    args = rq.parse_args([])
    assert args.control_vector == "omit"
    assert args.reasoning_effort == "default"
    cvec = rq.parse_control_vector_arg(args.control_vector)
    assert cvec is None
    payload = rq.build_chat_payload(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        temperature=0.0,
        seed=42,
        control_vector=cvec,
        reasoning_effort=args.reasoning_effort,
    )
    assert "control_vector" not in payload
    assert "reasoning_effort" not in payload
    assert "chat_template_kwargs" not in payload
    assert rq.build_ttc_headers(control_vector_str=args.control_vector) == {}

    # Preset selection and balanced quick slicing
    assert rq.parse_pillars_arg("", preset="full") == rq.PILLAR_ORDER
    assert rq.parse_pillars_arg("", preset="core") == rq.CORE_PILLARS
    assert rq.parse_pillars_arg("", preset="quick") == rq.CORE_PILLARS
    assert rq.parse_pillars_arg("bfcl,aime", preset="quick") == ["bfcl", "aime"]
    aime_q = rq.select_pillar_rows("aime", ds.load_aime_dataset(), preset="quick", limit=0)
    assert len(aime_q) == 20
    assert sum(1 for r in aime_q if int(r["year"]) == 2024) == 10
    assert sum(1 for r in aime_q if int(r["year"]) == 2025) == 10


# ---------------------------------------------------------------------------
# 2. RULER Probe Generation & Grading (32K / 64K / 128K / 256K & Capped 128K)
# ---------------------------------------------------------------------------

def test_ruler_tiers_and_generation_256k() -> None:
    tiers = rq.resolve_ruler_tiers("128k,256k", model_max_ctx=262144)
    assert tiers == [32768, 65536, 131072, 262144], f"Unexpected tiers: {tiers}"

    p1 = rq.generate_ruler_probes(tiers, total_probes=24, seed=42)
    p2 = rq.generate_ruler_probes(tiers, total_probes=24, seed=42)
    assert len(p1) == 24
    assert [x["id"] for x in p1] == [x["id"] for x in p2]
    assert [x["gold"] for x in p1] == [x["gold"] for x in p2]
    assert p1[0]["context"][:500] == p2[0]["context"][:500]
    assert len({x["id"] for x in p1}) == 24

    for t in tiers:
        sub = [x for x in p1 if x["tier_tokens"] == t]
        assert len(sub) == 6
        assert sum(1 for x in sub if x["subtask"] == "mniah") == 3
        assert sum(1 for x in sub if x["subtask"] == "vt") == 3
        for x in sub:
            assert int(t * 0.80) <= x["approx_tokens"] <= int(t * 0.96)


def test_ruler_tiers_capped_at_128k() -> None:
    tiers = rq.resolve_ruler_tiers("128k,256k", model_max_ctx=131072)
    assert tiers == [32768, 65536, 131072]
    probes = rq.generate_ruler_probes(tiers, total_probes=24, seed=42)
    assert len(probes) == 24
    assert all(p["tier_tokens"] <= 131072 for p in probes)


def test_ruler_grading_mniah_and_vt() -> None:
    tiers = [32768, 65536, 131072]
    probes = rq.generate_ruler_probes(tiers, total_probes=6, seed=42)
    mniah = next(p for p in probes if p["subtask"] == "mniah")
    vt = next(p for p in probes if p["subtask"] == "vt")

    good_mniah = f"Cipher: {mniah['gold_parts'][0]}, Carrier: {mniah['gold_parts'][1]}, Seal: {mniah['gold_parts'][2]}."
    ok, info = rq.grade_ruler_item(good_mniah, mniah)
    assert ok and not info["missing"]

    partial_mniah = f"Cipher: {mniah['gold_parts'][0]}, Carrier: {mniah['gold_parts'][1]}."
    ok_p, info_p = rq.grade_ruler_item(partial_mniah, mniah)
    assert not ok_p and len(info_p["missing"]) == 1

    good_vt = f"The final value is {vt['gold_parts'][0]}, originating from {vt['gold_parts'][1]}."
    ok_v, info_v = rq.grade_ruler_item(good_vt, vt)
    assert ok_v and not info_v["distractor_hit"]

    bad_vt_dist = f"Either {vt['gold_parts'][0]} or {vt['distractors'][0]} from {vt['gold_parts'][1]}."
    ok_vd, info_vd = rq.grade_ruler_item(bad_vt_dist, vt)
    assert not ok_vd and info_vd["distractor_hit"]


# ---------------------------------------------------------------------------
# 3. Official IFBench Dataset & Deterministic Verifier
# ---------------------------------------------------------------------------

def test_ifbench_dataset_and_verifier() -> None:
    rows = ds.load_ifbench_dataset()
    assert len(rows) == 300, f"Expected 300 IFBench rows, got {len(rows)}"
    assert len({r["_id"] for r in rows}) == len(rows)

    r0 = rows[0]
    kw0 = r0["kwargs"][0]
    good0 = (
        f"{kw0['keyword1']} "
        + " ".join([kw0["keyword2"]] * 2) + " "
        + " ".join([kw0["keyword3"]] * 3) + " "
        + " ".join([kw0["keyword4"]] * 5) + " "
        + " ".join([kw0["keyword5"]] * 7)
    )
    bad0 = f"Only {kw0['keyword1']} appears once."
    r_other = next((r for r in rows if r["instruction_id_list"] != ["count:keywords_multiple"]), rows[10])

    graded_pos = ifbench.grade_ifbench_batch([r0, r_other], {r0["_id"]: good0, r_other["_id"]: ""})
    assert graded_pos[r0["_id"]]["strict_pass"] is True
    assert graded_pos[r0["_id"]]["loose_pass"] is True
    assert graded_pos[r_other["_id"]]["strict_pass"] is False

    graded_neg = ifbench.grade_ifbench_batch([r0], {r0["_id"]: bad0})
    assert graded_neg[r0["_id"]]["strict_pass"] is False


# ---------------------------------------------------------------------------
# 4. BFCL, BigCodeBench-Hard, and AIME Graders
# ---------------------------------------------------------------------------

def test_bfcl_bcb_aime_integrity() -> None:
    bfcl_rows = ds.load_bfcl_dataset("simple")
    assert len(bfcl_rows) == 400
    tools, nmap = bfcl.bfcl_functions_to_openai_tools(bfcl_rows[0]["function"])
    assert tools and nmap

    # BFCL exact AST grading
    gt_entry = bfcl_rows[0]["ground_truth"][0]
    fn_name, fn_params = next(iter(gt_entry.items()))
    sample_args = {k: v[0] for k, v in fn_params.items() if v and v[0] != ""}
    assert bfcl.grade_bfcl_item([(fn_name, sample_args)], bfcl_rows[0]["ground_truth"]) is True
    assert bfcl.grade_bfcl_item([("wrong_func", sample_args)], bfcl_rows[0]["ground_truth"]) is False

    # BigCodeBench-Hard stdlib canonical unittest
    bcb_rows = ds.load_bcb_hard_dataset()
    assert len(bcb_rows) == 148
    stdlib_allow = {
        "os", "sys", "re", "json", "math", "collections", "itertools", "datetime",
        "random", "string", "csv", "statistics", "functools", "heapq", "bisect",
        "hashlib", "base64", "urllib", "pathlib", "shutil", "tempfile",
    }

    def _is_pure_stdlib(r: Dict[str, Any]) -> bool:
        raw = r.get("libs")
        libs = set(ast.literal_eval(raw)) if isinstance(raw, str) else set(raw or [])
        if not libs.issubset(stdlib_allow):
            return False
        tree = ast.parse(r["test"])
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] not in (stdlib_allow | {"unittest", "io", "time", "warnings", "mock"}):
                        return False
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] not in (stdlib_allow | {"unittest", "io", "time", "warnings"}):
                    return False
        return True

    stdlib_row = next((r for r in bcb_rows if _is_pure_stdlib(r)), bcb_rows[0])
    ok_bcb, err_bcb = bcb_hard.grade_bcb_hard_item(
        stdlib_row, f"```python\n{stdlib_row['canonical_solution']}\n```", grader_mode="local"
    )
    assert ok_bcb, f"BCB-Hard canonical self-test failed: {err_bcb}"

    # AIME 2024 + 2025 (60)
    aime_rows = ds.load_aime_dataset()
    assert len(aime_rows) == 60
    assert aime.grade_aime_item("Hence the answer is \\boxed{089}.", "89")[0]
    assert aime.grade_aime_item("We obtain \\boxed{\\text{204}}.", "204")[0]
    assert aime.grade_aime_item("The final answer is 7.", "007")[0]
    assert not aime.grade_aime_item("Hence \\boxed{088}.", "89")[0]


# ---------------------------------------------------------------------------
# 5. Loop Detector, SSE Stream Parser, Lexical Diversity & Prose Suite
# ---------------------------------------------------------------------------

def test_loop_detector_and_sse_parser() -> None:
    clean = "This is a concise technical explanation of distributed consensus protocols and state machines."
    assert rq.detect_repetition_loop(clean)[0] is False

    loopy_lines = "\n".join(["Let me verify step 3 again carefully and check."] * 8)
    assert rq.detect_repetition_loop(loopy_lines)[0] is True

    loopy_ngrams = "Intro text. " + ("the value must equal forty two now " * 40)
    assert rq.detect_repetition_loop(loopy_ngrams)[0] is True

    sse_lines = [
        b'data: {"choices":[{"delta":{"reasoning_content":"Step 1: "},"finish_reason":null}]}',
        b'data: {"choices":[{"delta":{"reasoning_content":"call tool."},"finish_reason":null}]}',
        b'data: {"choices":[{"delta":{"content":"Done."},"finish_reason":null}]}',
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"get_w","arguments":"{\\"city\\": "}}]},"finish_reason":null}]}',
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"eather","arguments":"\\"NYC\\"}"}}]},"finish_reason":"tool_calls"}]}',
        b'data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":18,"total_tokens":60}}',
        b"data: [DONE]",
    ]
    parsed = rq.parse_sse_lines(sse_lines, t0=time.monotonic() - 0.1)
    assert parsed["reasoning"] == "Step 1: call tool."
    assert parsed["content"] == "Done."
    assert parsed["finish_reason"] == "tool_calls"
    assert parsed["prompt_tokens"] == 42 and parsed["completion_tokens"] == 18
    assert len(parsed["tool_calls"]) == 1
    assert parsed["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == {"city": "NYC"}
    assert parsed["decode_tok_s"] > 0

    assert len(rq.PROSE_PROMPTS) == 16
    lex = rq.compute_lexical_diversity("The coastal wind rattles the lantern glass while snow drifts across the quay.")
    assert lex["distinct_2"] > 0.9 and lex["distinct_3"] > 0.9


# ---------------------------------------------------------------------------
# 6. End-to-End Mock Streaming Server Smoke Test + Resume + Compare CLI
# ---------------------------------------------------------------------------

def test_end_to_end_mock_server_resume_and_compare() -> None:
    call_counter = {"chat": 0}
    seen_payloads: list[Dict[str, Any]] = []

    class MockRadianceHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                body = json.dumps({"data": [{"id": "mock-radiance-quant"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.endswith("/metrics"):
                body = b"radiance_vram_used_bytes 18253611008\nradiance_kv_cache_usage 0.12\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            seen_payloads.append(req)
            call_counter["chat"] += 1

            reply = "Therefore the final answer is \\boxed{42}."
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-TTC-Effective-N", "1")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"reasoning_content": "Thinking..."}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": reply}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144}},
            ]
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True

    srv = ThreadedTCPServer(("127.0.0.1", 0), MockRadianceHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        with tempfile.TemporaryDirectory(prefix="qb_smoke_") as td:
            out_a = pathlib.Path(td) / "ref_iq8r"
            out_b = pathlib.Path(td) / "cand_iq4r"
            # Intentionally omit /v1 to test auto-normalization!
            base_url = f"http://127.0.0.1:{port}"
            for out_dir, label, w_gb in [(out_a, "Mock-IQ8R", "28.4"), (out_b, "Mock-IQ4R", "15.2")]:
                cli.main(
                    [
                        "--base-url", base_url,
                        "--pillars", "telemetry,bfcl,aime,ifbench,ruler,prose",
                        "--context-targets", "32k,64k",
                        "--model-max-ctx", "65536",
                        "--telemetry-batch", "2",
                        "--conc", "2",
                        "--ruler-conc", "2",
                        "--limit", "2",
                        "--weights-gb", w_gb,
                        "--kv-gb-per-128k", "5.8",
                        "--out-dir", str(out_dir),
                        "--label", label,
                    ]
                )

            assert all("control_vector" not in p for p in seen_payloads)
            sum_path = out_a / "quantbench_summary.json"
            assert sum_path.is_file()
            assert (out_a / "quantbench_report.md").is_file()
            assert (out_a / "prose_outputs.jsonl").is_file()
            assert (out_a / "ifbench_graded.jsonl").is_file()
            summary = json.loads(sum_path.read_text(encoding="utf-8"))
            assert summary["telemetry"]["ok"] is True
            assert summary["telemetry"]["server_metrics"]["available"] is True
            assert summary["pillars"]["aime"]["n_done"] == 2

            # Verify --resume makes ZERO additional /chat/completions calls
            calls_before = call_counter["chat"]
            cli.main(
                [
                    "--base-url", base_url,
                    "--pillars", "telemetry,bfcl,aime,ifbench,ruler,prose",
                    "--context-targets", "32k,64k",
                    "--model-max-ctx", "65536",
                    "--telemetry-batch", "2",
                    "--limit", "2",
                    "--out-dir", str(out_a),
                    "--label", "Mock-IQ8R",
                    "--resume",
                ]
            )
            assert call_counter["chat"] == calls_before

            # Verify `radiance-quantbench compare --ref ... --cand ...` subcommand + paired stats
            cmp_md = pathlib.Path(td) / "cmp.md"
            cmp_png = pathlib.Path(td) / "cmp.png"
            cli.main(
                [
                    "compare",
                    "--ref", str(out_a),
                    "--cand", str(out_b),
                    "--discord",
                    "--out-md", str(cmp_md),
                    "--out-png", str(cmp_png),
                ]
            )
            md_txt = cmp_md.read_text(encoding="utf-8")
            assert "Paired Item-Level Statistics" in md_txt
            assert "McNemar p" in md_txt
            assert cmp_png.is_file() and cmp_png.stat().st_size > 15_000
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 7. compare.py: True Relative % Math, McNemar, VRAM Fit, Markdown & PNG
# ---------------------------------------------------------------------------

def _make_mock_summary(
    label: str,
    *,
    cv: str,
    kld: float,
    top1: float,
    weights_gb: float,
    kv_128k_gb: float,
    bfcl: float,
    bcb: float,
    aime_acc: float,
    ifb: float,
    ruler: float,
    ruler_256k: float,
    c1_tps: float,
    c6_tps: float,
    loop_pct: float,
    trunc_pct: float,
    avg_tok: float,
) -> Dict[str, Any]:
    return {
        "schema_version": "radiance_quantbench_v1",
        "meta": {
            "label": label,
            "model": "Sample-27B",
            "control_vector": cv,
            "reasoning_effort": "high",
            "kld": kld,
            "top1_agree": top1,
            "weights_gb": weights_gb,
            "kv_gb_per_128k": kv_128k_gb,
            "runtime_overhead_gb": 1.5,
            "model_max_ctx": 262144,
        },
        "telemetry": {
            "ok": True,
            "c1_decode_tok_s": c1_tps,
            "c1_ttft_ms": 145.0,
            "batch_conc": 6,
            "batch_agg_tok_s": c6_tps,
            "batch_per_stream_tok_s": round(c6_tps / 6.0, 2),
        },
        "pillars": {
            "bfcl": {"label": "BFCL (Tools)", "n_total": 400, "n_done": 400, "n_pass": int(round(400 * bfcl / 100)), "accuracy_pct": bfcl, "avg_completion_tokens": 185.0, "loops": 0, "truncated": 0},
            "bcb_hard": {"label": "BigCodeBench-Hard", "n_total": 148, "n_done": 148, "n_pass": int(round(148 * bcb / 100)), "accuracy_pct": bcb, "avg_completion_tokens": 1420.0, "loops": int(loop_pct > 1), "truncated": 1},
            "aime": {"label": "AIME 2024+2025", "n_total": 60, "n_done": 60, "n_pass": int(round(60 * aime_acc / 100)), "accuracy_pct": aime_acc, "avg_completion_tokens": 6200.0, "loops": 0, "truncated": 0},
            "ifbench": {"label": "IFBench (OOD)", "n_total": 300, "n_done": 300, "n_pass": int(round(300 * ifb / 100)), "accuracy_pct": ifb, "avg_completion_tokens": 410.0, "loops": 0, "truncated": 0},
            "ruler": {
                "label": "RULER Long-Ctx",
                "n_total": 24,
                "n_done": 24,
                "n_pass": int(round(24 * ruler / 100)),
                "accuracy_pct": ruler,
                "avg_completion_tokens": 92.0,
                "loops": 0,
                "truncated": 0,
                "extra": {
                    "by_tier": {
                        "32K": {"n": 6, "pass": 6, "pct": 100.0},
                        "64K": {"n": 6, "pass": 6, "pct": 100.0},
                        "128K": {"n": 6, "pass": 6, "pct": 100.0},
                        "256K": {"n": 6, "pass": int(round(6 * ruler_256k / 100)), "pct": ruler_256k},
                    }
                },
            },
        },
        "health": {
            "total_items": 932,
            "total_done": 932,
            "avg_output_tokens": avg_tok,
            "loop_rate_pct": loop_pct,
            "trunc_rate_pct": trunc_pct,
        },
    }


def test_compare_math_markdown_discord_and_png() -> None:
    rel = cq.true_relative_delta_pct(91.50, 85.20)
    assert rel is not None and abs(rel - 7.394366) < 1e-3
    assert abs(cq.mcnemar_exact_pvalue(0, 10) - (2.0 / 1024.0)) < 1e-9
    assert cq.mcnemar_exact_pvalue(5, 5) == 1.0

    fit_16 = cq.compute_vram_tier_fit(tier_gb=16, weights_gb=11.4, kv_gb_per_128k=3.2, runtime_overhead_gb=1.5, model_max_ctx=262144)
    assert fit_16["fits_128k"] is False
    fit_24 = cq.compute_vram_tier_fit(tier_gb=24, weights_gb=11.4, kv_gb_per_128k=3.2, runtime_overhead_gb=1.5, model_max_ctx=262144)
    assert fit_24["fits_128k"] is True and fit_24["fits_ext"] is True
    assert fit_24["max_ctx_tokens"] == 262144

    with tempfile.TemporaryDirectory(prefix="cmp_quants_") as td:
        tdp = pathlib.Path(td)
        d_exl = tdp / "exl3_3p5"
        d_iq3 = tdp / "iq3r"
        d_iq2 = tdp / "iq2r"
        for d, payload in [
            (d_exl, _make_mock_summary("EXL3-3.5bpw", cv="omit", kld=0.0285, top1=93.8, weights_gb=12.6, kv_128k_gb=4.2, bfcl=88.50, bcb=29.05, aime_acc=75.00, ifb=73.67, ruler=91.67, ruler_256k=66.7, c1_tps=61.4, c6_tps=248.0, loop_pct=1.18, trunc_pct=0.86, avg_tok=812.0)),
            (d_iq3, _make_mock_summary("IQ3R (Radiance)", cv="omit", kld=0.0192, top1=95.4, weights_gb=12.1, kv_128k_gb=4.2, bfcl=90.75, bcb=31.76, aime_acc=78.33, ifb=76.33, ruler=95.83, ruler_256k=83.3, c1_tps=68.9, c6_tps=292.4, loop_pct=0.32, trunc_pct=0.43, avg_tok=745.0)),
            (d_iq2, _make_mock_summary("IQ2R (24GB Fit)", cv="omit", kld=0.0410, top1=91.1, weights_gb=9.6, kv_128k_gb=4.2, bfcl=87.25, bcb=27.70, aime_acc=71.67, ifb=71.00, ruler=87.50, ruler_256k=50.0, c1_tps=79.5, c6_tps=341.0, loop_pct=0.75, trunc_pct=0.64, avg_tok=768.0)),
        ]:
            d.mkdir(parents=True)
            (d / "quantbench_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        out_md = tdp / "compare.md"
        out_png = tdp / "compare.png"
        cq.main(
            [
                "--ref", str(d_exl),
                "--cand", str(d_iq3), str(d_iq2),
                "--target", "1",
                "--title", "Sample-27B — IQ3R vs. EXL3-3.5bpw (Mock Scorecard)",
                "--discord",
                "--out-md", str(out_md),
                "--out-png", str(out_png),
            ]
        )
        md_txt = out_md.read_text(encoding="utf-8")
        assert "TRUE RELATIVE %" in md_txt
        assert "Multi-Domain KLD" in md_txt
        assert "16 GB Tier" in md_txt and "24 GB Tier" in md_txt and "32 GB Tier" in md_txt
        assert "+2.54%" in md_txt

        discord_txt = cq.render_discord_summary(
            [cq.load_run_summary(str(d_exl)), cq.load_run_summary(str(d_iq3))],
            baseline_idx=0,
            target_idx=1,
        )
        assert "MACRO AVG" in discord_txt and "```" in discord_txt

        assert out_png.is_file() and out_png.stat().st_size > 20_000
        with Image.open(out_png) as im:
            assert im.format == "PNG"
            assert im.width >= 1400 and im.height >= 900
