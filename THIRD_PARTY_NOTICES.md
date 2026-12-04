# Third-Party Notices

Radiance QuantBench bundles or vendors the following open-source datasets and evaluation components. All bundled data files are verified against `radiance_quantbench/data/manifest.json`.

---

## 1. allenai/IFBench
- **Source:** https://github.com/allenai/IFBench
- **Dataset:** `radiance_quantbench/data/IFBench_test.jsonl` (300 items, 58 out-of-distribution verifiable constraints)
- **Vendored Evaluator:** `radiance_quantbench/vendor/IFBench/`
- **License:** Apache License 2.0 (see `radiance_quantbench/vendor/IFBench/LICENSE`)
- **Attribution:** Copyright 2025 Allen Institute for AI and The Google Research Authors.

## 2. Berkeley Function Calling Leaderboard (BFCL)
- **Source:** https://github.com/ShishirPatil/gorilla (Berkeley Function Calling Leaderboard)
- **Datasets:** `radiance_quantbench/data/bfcl_400.jsonl` (400 items) and `radiance_quantbench/data/bfcl_400_mixed.jsonl` (400 items)
- **License:** Apache License 2.0
- **Attribution:** Gorilla LLM / UC Berkeley Sky Computing Lab.

## 3. BigCodeBench-Hard
- **Source:** https://huggingface.co/datasets/bigcode/bigcodebench-hard (v0.1.4)
- **Dataset:** `radiance_quantbench/data/bigcodebench_hard_148.jsonl` (148 items)
- **License:** Apache License 2.0
- **Attribution:** BigCode Project.

## 4. AIME 2024 & AIME 2025
- **Source:** Public American Invitational Mathematics Examination (AIME) 2024 and 2025 problem sets (60 integer-answer problems, 0–999)
- **Dataset:** `radiance_quantbench/data/aime_2024_2025_60.jsonl` (60 items)
- **License:** Public competition problems / MIT-licensed Hugging Face dataset mirrors.
