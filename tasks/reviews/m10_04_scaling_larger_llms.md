# QA Review — `m10_04_scaling_larger_llms`

**Task:** M10.4 Scaling Up: Larger LLMs and Memory Budgets (`b2` PDF pages 383–389, printed 358–364; `b1` ch. 1 framing pages 23–38)
**Notebook:** `10_deployment/m10_04_scaling_larger_llms.ipynb`
**Author agent:** `author-taskboard-completion`
**QA agent:** `qa-taskboard-completion` (fresh — `author_history[-1] = author-taskboard-completion`)
**Attempt:** 1 of 2
**Promoted module / test:** none (`promoted_module: null`, `test_file: null`)
**Verified command:** `uv run python scripts/nb_tool.py execute ... --device cpu --timeout 60`; `nb_tool.py validate --require-executed`; ten-point rubric
**Measured runtime:** **7.1 s** (device=cpu, timeout/cell=60 s)
**Verdict:** **PASS — 10/10**

## 1. Mechanical checks

| # | Check | Result |
| ---: | :--- | :--- |
| 1 | CPU execute with 60 s per-cell timeout | **EXECUTED in 7.1 s**, 0 tracebacks, 17/17 code cells executed |
| 2 | `validate --require-executed` | `PASS (kernel=llm-reasoning-lab, code=17, cells=38)` |
| 3 | `stats --json` | `markdown_words=4055`, `avg_words_nontrivial_markdown=193.1`, `details_blocks=5`, `starter_code_cells=3`, `has_fast_demo=true`, `stub_markers=[]` |
| 4 | Required lessons present | 10.11 @ cell 2, 10.12 @ cell 15, 10.13 @ cell 28 |
| 5 | Every non-starter code cell followed by Markdown | yes (0 adjacency exceptions; no code cell >40 lines) |
| 6 | `notebook-hygiene-auditor` | no CRITICAL/WARNING findings |

## 2. Ten-point rubric

| # | Check | Result | Evidence |
| ---: | :--- | :---: | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate` PASS; 38 cells (21 Markdown / 17 code) |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, <60 s | **PASS** | executed in 7.1 s; 17/17 code cells; 0 error outputs |
| 3 | All `required_lessons` present, incremental depth, no stubs, no undigested >40-line wall | **PASS** | Lessons at cells **2/15/28**; words per lesson 1255/1137/1320; code cells 6/6/4; figures 2/1/1; `stub_markers: []`; no >40-line code cell |
| 4 | Every `owned_gap_api` has toy JIT micro-lesson before production use; every `referenced_gap_api` has reminder + link | **PASS** | `VRAM budgeting`: concept cell 15 + real `KVCache` byte-count micro-lesson cell **16–17** (fp32 vs bf16 identity) before full tables. `quantized memory sizing`: cells **15/17–19** with packed `uint8` int4 + fp16 scale toy before helper formulas. `KV cache preallocation` and `torch.bfloat16`: reminders + resolving link to M10.1 in cells 0/15 |
| 5 | Every non-starter code cell followed by accurate walkthrough; claims/outputs match executed stdout; gotchas reproduce | **PASS** | Every non-starter code cell followed by Markdown; 3 `Watch out` callouts; quoted byte values `32,768 B / 16,384 B / 2.0x`, `512 B + 16 B = 528 B (0.515625 B/param)`, parameter tables, hardware-fit grid, and bandwidth ceilings match executed outputs; fast stdout unchanged from baseline |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter + `<details>` | **PASS** | Starter cells at **13, 26, 35** = 1 per lesson; `details_blocks=5`; takeaway/exercise blocks present in all three lessons |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced LaTeX | **PASS** | Original prose and 16 ASCII/text flow blocks; balanced LaTeX; all relative links resolve; no copied source-PDF prose |
| 8 | `get_artifacts_dir()` I/O, `get_device()`, `FAST_DEMO=True` + faithful `else:` | **PASS** | Setup cell 1: `set_seed(123)`, `DEVICE = get_device()`, prints both; `FAST_DEMO=True` offline math/tiny models; variants fixture under `get_artifacts_dir("fixtures/m10_04_scaling_larger_llms")`; no `.cuda()`, `sys.path`, absolute paths, or network calls. Full-mode `else` config uses official `Qwen/Qwen3-4B-Base` / `Qwen/Qwen3-4B` repo ids and cell 29 now reads those keys via `SCALE_CFG.get(...)` so the checkpoint comparison uses the configured repositories; all remaining cells remain valid at full scale |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md` | **PASS (N/A)** | `promoted_module`/`test_file` are `null`; only the task-owned notebook was edited |
| 10 | `./books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` untouched; no task scratch under `artifacts/tmp/`; changes confined to owned notebook and task/review records |

## 3. Notes

- All three lessons complete with generated figures and reading guides.
- Exact VRAM arithmetic is grounded in real `KVCache` tensors and a real packed-int4 toy before the full formula tables.
- No unresolved review blockers.
