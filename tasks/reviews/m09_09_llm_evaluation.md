# QA Review — `m09_09_llm_evaluation`

**Task:** M9.9 Evaluating LLMs: Benchmarks, Elo, and Judges (`b2` PDF pages 402–421, printed 377–396; ch. 1 framing pages 26–42)
**Notebook:** `09_reasoning_rl/m09_09_llm_evaluation.ipynb`
**Author agent:** `author-taskboard-completion`
**QA agent:** `qa-taskboard-completion` (fresh — `author_history[-1] = author-taskboard-completion`)
**Attempt:** 1 of 2
**Promoted module / test:** none (`promoted_module: null`, `test_file: null`)
**Verified command:** `uv run python scripts/nb_tool.py execute ... --device cpu --timeout 60`; `nb_tool.py validate --require-executed`; ten-point rubric
**Measured runtime:** **7.8 s** (device=cpu, timeout/cell=60 s)
**Verdict:** **PASS — 10/10**

## 1. Mechanical checks

| # | Check | Result |
| ---: | :--- | :--- |
| 1 | CPU execute with 60 s per-cell timeout | **EXECUTED in 7.8 s**, 0 tracebacks, 24/24 code cells executed |
| 2 | `validate --require-executed` | `PASS (kernel=llm-reasoning-lab, code=24, cells=53)` |
| 3 | `stats --json` | `markdown_words=5625`, `avg_words_nontrivial_markdown=194.0`, `details_blocks=6`, `starter_code_cells=4`, `has_fast_demo=true`, `stub_markers=[]` |
| 4 | Required lessons present | 9.34 @ cell 2, 9.35 @ cell 11, 9.36 @ cell 28, 9.37 @ cell 39 |
| 5 | Every non-starter code cell followed by Markdown | yes (0 adjacency exceptions; no code cell >40 lines) |
| 6 | `notebook-hygiene-auditor` | no CRITICAL/WARNING findings |

## 2. Ten-point rubric

| # | Check | Result | Evidence |
| ---: | :--- | :---: | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate` PASS; 53 cells (29 Markdown / 24 code) |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, <60 s | **PASS** | executed in 7.8 s; 24/24 code cells; 0 error outputs |
| 3 | All `required_lessons` present, incremental depth, no stubs, no undigested >40-line wall | **PASS** | Lessons at cells **2/11/28/39**; words per lesson 1304/1488/1068/1515; code cells 4/8/5/6; figures 1/1/1/1; `stub_markers: []`; no >40-line code cell |
| 4 | Every `owned_gap_api` has toy JIT micro-lesson before production use; every `referenced_gap_api` has reminder + link | **PASS** | `multiple-choice evaluation`: concept cell 11 + toy 6-token vocab micro-lesson cells **12–13**, before full MMLU scoring. `Elo rating`: concept cell 28 + one-match toy update cells **29–30**, before production Elo function. `LLM-as-a-judge`: concept cell 39 + rubric-prompt/parser micro-lesson cells **40–41**, before judge cases. Referenced `sympy`/`qwen3 model`: reminders + working links in cells 0/2; prerequisites link resolves |
| 5 | Every non-starter code cell followed by accurate walkthrough; claims/outputs match executed stdout; gotchas reproduce | **PASS** | Every non-starter code cell followed by Markdown; quoted exact-match `0/8`, verifier `5/8`, four-way logprob accuracy `16.67%`, generated-letter `0.00%`, Elo sum `2000.0` after one match, judge parser `3` vs naive `5`, and swap-consistency matrix match executed stdout; fast-path stdout unchanged from baseline for all unchanged code cells |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter + `<details>` | **PASS** | Starter cells at **9, 26, 37, 50** = 1 per lesson; `details_blocks=6`; takeaway/exercise blocks present in all four lessons |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced LaTeX | **PASS** | Original prose; 23 ASCII/text flow blocks including new evaluation taxonomy figure; balanced LaTeX; all relative links resolve; no copied source-PDF prose |
| 8 | `get_artifacts_dir()` I/O, `get_device()`, `FAST_DEMO=True` + faithful `else:` | **PASS** | Setup cell 1: `set_seed(123)`, `DEVICE = get_device()`, both prints; offline fixture under `get_artifacts_dir("fixtures/m09_09_llm_evaluation")`; fast path uses offline rubric judge and tiny `Qwen3Model`. Full-mode fixes: cell 16 loads real `cais/mmlu` test items via `datasets`; cell 18 adds `load_full_mc_backend()` downloading `Qwen/Qwen3-0.6B-Base` tokenizer and safetensors, renaming released keys into `Qwen3Model`; fast path still uses `TinyMCTokenizer`/tiny model and identical outputs; cell 44 routes judge calls to local Ollama only when `judge_backend == "ollama"`; no fast-path network calls |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md` | **PASS (N/A)** | `promoted_module`/`test_file` are `null`; only the task-owned notebook was edited |
| 10 | `./books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` untouched; no task scratch under `artifacts/tmp/`; changes confined to owned notebook and task/review records |

## 3. Notes

- Four lessons complete with generated figures and reading guides.
- Full-mode MMLU/model/Ollama paths are implemented; fast mode remains fully offline and deterministic.
- No unresolved review blockers.
