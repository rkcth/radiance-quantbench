# Radiance QuantBench

**Radiance QuantBench** is a standalone, resumable quantization discrimination benchmark suite built for evaluating quantization formats and recipes (IQR, EXL3, FP8, mixed-precision) against live **Radiance** OpenAI-compatible inference endpoints.

Everything—pinned datasets, SHA-256 checksums, vendored `allenai/IFBench` deterministic verifier, NLTK corpora, and the full BigCodeBench-Hard scientific Python stack—is bundled in a single CPU-only Docker image so you can benchmark any quant with one command.

---

## Quick Start (Docker — Recommended)

### 1. Run QuantBench Against a Running Radiance Server

Start your Radiance server (default `http://127.0.0.1:8000/v1`), then run:

```bash
# Full evaluation (all 7 pillars; 932 scored items + 16 prose prompts):
docker run --rm --network host \
  -v "$PWD/qb-runs:/out" \
  codeberg.org/rkcth/radiance-quantbench:latest \
  --base-url http://127.0.0.1:8000/v1 \
  --label "MyModel-IQ4R" \
  --out-dir /out/iq4r \
  --resume

# Fast screening preset (~268 scored items across all 5 scored pillars):
docker run --rm --network host \
  -v "$PWD/qb-runs:/out" \
  codeberg.org/rkcth/radiance-quantbench:latest \
  --preset quick \
  --base-url http://127.0.0.1:8000/v1 \
  --label "MyModel-IQ4R-quick" \
  --out-dir /out/iq4r_quick \
  --resume
```

> **Tip:** `--base-url http://127.0.0.1:8000` (without `/v1`) works too, and `--model` is auto-discovered from `GET /v1/models` if omitted. Progress is checkpointed after every item, so `--resume` safely picks up after any interruption.

### Presets & Expected Runtime

Wall-clock time scales directly with model decode throughput (`tok/s`), reasoning trace length (`--reasoning-effort`), and concurrency (`--conc`):

| Preset | Pillars | Scored Items | Fast / Non-Reasoning Model | Large Reasoning Model (`high` effort) |
|---|---|---:|---|---|
| `--preset quick` | `core` (capped) | 268 (+ telemetry) | ~10–25 min | ~45–90 min |
| `--preset core` | 5 scored + telemetry | 932 (+ telemetry) | ~30–60 min | Several hours (use `--resume`) |
| `--preset full` *(default)* | All 7 (+ 16 prose) | 932 + 16 prose | ~35–65 min | Several hours (use `--resume`) |

### 2. Compare 2+ Quants (Markdown, Paired McNemar Stats, Discord Table & PNG Scorecard)

```bash
docker run --rm \
  -v "$PWD/qb-runs:/out" \
  codeberg.org/rkcth/radiance-quantbench:latest \
  compare \
  --ref /out/iq8r \
  --cand /out/iq4r /out/iq3r \
  --discord \
  --out-md /out/compare.md \
  --out-png /out/compare.png
```

### 3. Offline Self-Check (Zero GPU / Server Calls)

```bash
docker run --rm codeberg.org/rkcth/radiance-quantbench:latest --dry-run
```

---

## Native Python Install (`pip` / `uvx`)

```bash
pip install git+https://codeberg.org/rkcth/radiance-quantbench.git
# Verify bundled datasets & graders offline:
radiance-quantbench --dry-run

# Run against a local Radiance endpoint:
radiance-quantbench \
  --base-url http://127.0.0.1:8000/v1 \
  --label "MyModel-IQ4R" \
  --out-dir ./qb-runs/iq4r \
  --resume

# Compare runs:
radiance-quantbench compare --ref ./qb-runs/iq8r --cand ./qb-runs/iq4r ./qb-runs/iq3r --out-png ./qb-runs/scorecard.png
```

*(Note: Native installs run IFBench, BFCL, AIME, RULER, Prose, and Telemetry out of the box. For full BigCodeBench-Hard scientific library coverage without installing heavy dependencies locally, use the prebuilt CPU Docker image above.)*

---

## The 7 Evaluation Pillars

| # | Pillar | Items | Grader | What It Catches |
|---|---|---:|---|---|
| 1 | `telemetry` | 8 probes | SSE stream timing + `/metrics` | Live `c=1` and batched `c=6` decode tok/s, TTFT, plus cross-pillar repetition loop & truncation rates |
| 2 | `bfcl` | 400 | Exact AST tool-call matcher | Schema/JSON drift, malformed arguments, missed parallel function calls |
| 3 | `bcb_hard` | 148 | Isolated `unittest` execution | Subtle code bugs, broken imports, syntax/indentation decay in low-bit quants |
| 4 | `aime` | 60 | Exact `0..999` integer extractor | Multi-step mathematical reasoning degradation (AIME 2024 + 2025) |
| 5 | `ifbench` | 300 | Official `allenai/IFBench` verifier | Out-of-distribution strict/loose constraint following (58 OOD verifiable constraints) |
| 6 | `ruler` | 24 | Deterministic regex/distractor check | Long-context retrieval & 4-hop variable tracking at 32K, 64K, 128K, and `min(model_max_ctx, 256K)` (`seed=42`) |
| 7 | `prose` | 16 | Saved JSONL + Distinct-2/3 richness | Writing/editing quality outputs ready for optional blind pairwise judging |

---

## Key Flags

### Runner (`radiance-quantbench [flags]`)

| Flag | Default | Description |
|---|---|---|
| `--base-url` | `http://127.0.0.1:8000/v1` | Radiance OpenAI-compatible endpoint (auto-appends `/v1` if omitted) |
| `--model` | *(auto)* | Model ID (auto-discovered via `GET /v1/models` when omitted) |
| `--api-key` / `--api-key-file` | `RADIANCE_API_KEY` | Optional Bearer token |
| `--label` | *(derived)* | Human-readable run label shown in reports and scorecards |
| `--out-dir` | `qb-runs/<label>` | Output directory for per-pillar JSONLs, `quantbench_summary.json`, `quantbench_report.md` |
| `--resume` | `false` | Resume from existing per-pillar checkpoints |
| `--preset` | `full` | `full` (all 7 pillars), `core` (6 pillars, no prose), or `quick` (~268 scored items: BFCL 100, BCB-Hard 40, AIME 20, IFBench 100, RULER 8) |
| `--pillars` | *(from preset)* | Override `--preset`: `all`, `core`, or comma-separated subset |
| `--conc` / `--ruler-conc` | `6` / `2` | Request concurrency for standard pillars and long-context RULER |
| `--context-targets` | `128k,256k` | Target context sizes for RULER probes |
| `--model-max-ctx` | `262144` | Caps RULER probe tiers to the model's native context window |
| `--temperature` / `--seed` | `0.0` / `42` | Deterministic greedy decoding by default |
| `--reasoning-effort` | `default` | `default\|none\|low\|medium\|high\|xhigh` (`default` omits payload override) |
| `--control-vector` | `omit` | Optional Radiance control vector: `omit\|off\|on\|auto\|<slot>\|<a,b>` |
| `--bcb-grader` | `local` | `local` (default), `docker`, or `defer` (save outputs and grade later with `--regrade-bcb`) |
| `--weights-gb` / `--kv-gb-per-128k` | *(optional)* | Optional memory metadata for 16 GB / 24 GB / 32 GB hardware-tier fit tables |
| `--kld` / `--top1-agree` | *(optional)* | Optional distributional KLD / Top-1 agreement baseline metrics |
| `--limit` | `0` | Cap items per pillar for fast smoke tests (`0` = full suite) |
| `--dry-run` | `false` | Offline SHA-256 dataset & grader self-test (zero GPU/HTTP calls) |

### Comparator (`radiance-quantbench compare [flags]`)

- Pass runs via `--ref <dir> --cand <dir1> [dir2 ...]` **or** positionally (`compare <dir0> <dir1> [dir2 ...] --baseline 0`).
- Automatically computes **TRUE RELATIVE % deltas** (`100 * (cand - base) / base`), **paired item-level McNemar exact p-values** (when per-pillar JSONLs are present), hardware-tier VRAM fit (`--vram-tiers 16,24,32`), optional `--discord` fenced summary, `--out-md`, and `--out-png`.

---

## Example Comparison Output

| Pillar | IQ8R (Ref) | IQ4R | IQ3R | IQ4R vs. IQ8R (Rel %) |
|---|---:|---:|---:|---:|
| **BFCL** (400, Tools) | 91.25% (365/400) | 90.75% (363/400) `-0.5%` | 89.50% (358/400) `-1.9%` | **-0.55%** |
| **BigCodeBench-Hard** (148, Code) | 32.43% (48/148) | 31.76% (47/148) `-2.1%` | 30.41% (45/148) `-6.2%` | **-2.07%** |
| **AIME 2024+2025** (60, Math) | 78.33% (47/60) | 78.33% (47/60) `+0.0%` | 75.00% (45/60) `-4.3%` | **+0.00%** |
| **IFBench** (300, OOD IF) | 76.67% (230/300) | 76.33% (229/300) `-0.4%` | 74.00% (222/300) `-3.5%` | **-0.44%** |
| **RULER Long-Ctx** (24, 32K-256K) | 95.83% (23/24) | 95.83% (23/24) `+0.0%` | 91.67% (22/24) `-4.3%` | **+0.00%** |
| **MACRO AVG (5 Pillars)** | **74.90%** | **74.60%** `-0.40%` | **72.12%** `-3.71%` | **-0.40%** |

---

## License & Third-Party Notices

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)). Bundled datasets and the vendored `allenai/IFBench` evaluator are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
