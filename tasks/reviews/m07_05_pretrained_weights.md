# QA Review — `m07_05_pretrained_weights`

**Task:** M7.5 Checkpoints and Real GPT-2 Weights
**Notebook:** `07_llm_pipeline/m07_05_pretrained_weights.ipynb`
**Promoted module:** `src/from_scratch_lib/book1/gpt2.py` · **Test:** `tests/book1/test_gpt2.py`
**Source slice:** `b1` PDF pages 181–190 (printed 159–168)
**Reviewer:** `qa-wf25-m07_05_pretrained_weights` (independent — `author_history[-1]` is `author-wf25-m07_05_pretrained_weights`)
**Reviewed at:** 2026-12-13 (Asia/Calcutta)

---

## Measured runtime

| Item | Value |
| :--- | :--- |
| `nb_tool.py execute --device cpu --timeout 60` | **9.0 s** (tool-reported) |
| Wall clock incl. `uv` startup | 10.32 s |
| Budget (`requires_fast_demo`) | < 60 s → **PASS, 6.7× headroom** |
| Tracebacks | 0 |
| Device | `cpu` (`LLM_LAB_DEVICE=cpu`) |
| `torch` | 2.15.0+cpu |

## Commands run (verbatim)

```text
uv run python scripts/task_ctl.py claim --role qa --agent qa-wf25-m07_05_pretrained_weights --task-id m07_05_pretrained_weights --json
uv run python scripts/nb_tool.py execute 07_llm_pipeline/m07_05_pretrained_weights.ipynb --device cpu --timeout 60   -> EXECUTED ... in 9.0s
uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_05_pretrained_weights.ipynb --require-executed          -> PASS (kernel=llm-reasoning-lab, code=30, cells=89)
uv run python scripts/nb_tool.py stats 07_llm_pipeline/m07_05_pretrained_weights.ipynb --json
uv run python scripts/nb_tool.py read-outputs 07_llm_pipeline/m07_05_pretrained_weights.ipynb
uv run ruff check src/from_scratch_lib/book1/gpt2.py tests/book1/test_gpt2.py                                          -> All checks passed!
uv run pytest tests/book1/test_gpt2.py -q                                                                              -> 21 passed
uv run python scripts/inspect_pdf.py pages b1 --start 181 --end 190
```

## `stats --json` snapshot

```json
{
  "total_cells": 89,
  "markdown_cells": 59,
  "code_cells": 30,
  "markdown_words": 9158,
  "avg_words_nontrivial_markdown": 155.2,
  "details_blocks": 4,
  "starter_code_cells": 3,
  "executed_code_cells": 30,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "07_llm_pipeline\\m07_05_pretrained_weights.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

---

## 10-point rubric

| # | Check | Verdict | Evidence (cell-indexed) |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no JSON corruption | **PASS** | `validate --require-executed` → `PASS`; `nbformat 4.5`; `kernelspec.name = llm-reasoning-lab`; 89 cells load and parse cleanly. |
| 2 | Clean top-to-bottom CPU run, 0 tracebacks, < 60 s | **PASS** | `execute --device cpu --timeout 60` → **9.0 s**, all 30 code cells `execution_count` 1–30, 0 tracebacks; refreshed stdout is byte-identical to every markdown quote (see cross-check table). |
| 3 | All `required_lessons`, full depth, no rushed tail, no stubs, no >40-line walls | **PASS** | Lessons at cells **11** `## 7.15 Checkpointing a full training state`, **36** `## 7.16 Loading GPT-2 weights`, **69** `## 7.17 Verifying a pretrained model`. Code cycles per lesson: 7.15 = cells 13,16,19,22,25,28,31 (7); 7.16 = 38,41,44,47,50,52,55,58,61,64 (10); 7.17 = 71,74,77,80 (4) + 3 diagrams. 9158 markdown words (floor 1200). Longest code cell = 38 lines (cell 50), then 36 (47), 35 (86), 33 (1), 32 (44) — all under the 40 ceiling; cell 44's length is explicitly justified at cell 45 ("about thirty lines because the published format has about thirty names"). `stub_markers: []`. Tail lesson 7.17 is not rushed (cells 69–84: 3 checks + loss race + takeaway + exercise). |
| 4 | `owned_gap_apis` toy JIT micro-lessons before production use; `referenced_gap_apis` reminder + working link | **PASS** | `optimizer.state_dict()` → md **15** / toy code **16** / walkthrough **17**, before first production use at **19**. `map_location` → md **24** / toy **25** / walkthrough **26**. `nn.Parameter(torch.tensor(...))` → md **37** / toy **38** / walkthrough **39**, before first production use in `assign` at **58**. `huggingface_hub` → md **40** / inspection code **41** (no download) / walkthrough **42**, before the `else:` call at **47**. Referenced: `state_dict` reminder + resolving link at **12** (and **8**); `safetensors.torch` reminder + resolving link at **43** and **49**. All target files exist (`part0_pytorch_foundations/08_save_load.ipynb`, `06_transformers/m06_06_qwen3_model.ipynb`). See advisory A2 for the one ordering nuance. |
| 5 | Every non-starter code cell followed by an accurate walkthrough; claims about executed behavior match stdout; gotchas reproduce | **PASS** | Full walkthrough chain verified: 1→2, 3→4, 5→6, 7→8, 9→10, 13→14, 16→17, 19→20, 22→23, 25→26, 28→29, 31→32, 34→35, 38→39, 41→42, 44→45, 47→48, 50→51, 52→53, 55→56, 58→59, 61→62, 64→65, 67→68, 71→72, 74→75, 77→78, 80→81, 83→84, 86→87. **26 quoted stdout values re-verified** (table below) — all match the refreshed execution. **Every gotcha re-run and reproduced**: cell 14 (`30400 − 28192 = 2208 = 69×32`), 17 (`state entries: 0` before first step), 23 (snapshot sum `14.6905 → 526.6905`, Δ`= 512.0 = 16×32`), 55 (`torch.transpose` on a `(96,)` bias → `Dimension out of range (expected to be in range of [-1, 0], but got 1)`), 59 (`Shape mismatch. Left: (4, 2), Right: (32, 128)`), 72 (`torch.equal(m, m.T.T)` → `True`), 78 (skipped tensor → `max logit difference: 1.9814`, `same argmax tokens: True`), 62 (inline loader with `qkv_bias=False` → reproduced as `AttributeError: 'NoneType' object has no attribute 'shape'`, i.e. the stated "None attribute"; the library's up-front `ValueError` is printed at cell 86). The four never-executed `<details>` **Expected output** blocks were run in a replay harness and reproduce **exactly**: cell 35 → `epochs recorded: 6` / `weights restored: True`; cell 68 → `file c_attn: (32, 96)` + three `(32, 32) | (32,)`; cell 84 → `positions compared: 32` / `argmax changes: 3` / `largest logit difference: 2.1973`; cell 88 → `112768 bytes`, `382503 … 3.39 x`, `115000 … 1.02 x`, `{'warm optimizer': 3.2957, 'cold optimizer': 3.558}`. |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` | **PASS** | 7.15: KT/exercise **33** → starter **34** (`# Your code here: add an epoch counter…`) → solution **35**. 7.16: **66** → starter **67** → solution **68**. 7.17: **82** → starter **83** → solution **84**. Exactly 3 starter cells = 1/lesson (`starter_code_cells: 3`); 4 `<details>` = 3 lesson solutions + 1 wrap-up book exercise (**88**). |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | PDF 181–190 read in full; the notebook shares no sentences, no code comments, no exercise wording with the book — different corpus (lighthouse-keeper vs "The Verdict"/"Every effort moves you"), different framing ("a checkpoint is a promise", the three-way verification, the loss race, the snapshot probe, the argmax probe are all new). Book's `assign`/`load_weights_into_gpt` semantics are reproduced faithfully but rewritten (`torch.as_tensor`…`.contiguous()` instead of `torch.tensor`, `torch.split` instead of `np.split`, object-level tying instead of a copy) and each change is explained. 3 ASCII diagrams exactly where flow/shape changes: **11** (in-memory objects → file → fresh objects), **36** (published layout → our attribute names), **69** (file → tree → checks). LaTeX delimiter scan over all 59 markdown cells (code fences stripped): **0 unbalanced `$`/`$$`**. Heading discipline holds (`#` only at cell 0, `##` only for lessons/wrap-up, `###` for sub-parts). |
| 8 | Artifact I/O via `get_artifacts_dir()`; `get_device()`; `FAST_DEMO=True` + faithful `else:` | **PASS** | All fixture/checkpoint I/O goes through `get_artifacts_dir`: **3** corpus, **19** checkpoint dir, **47** fixture. Setup **1** prints `torch:`/`device:` and calls `set_seed(123)` + `DEVICE = get_device()`. `FAST_DEMO = True` with a complete `else:` in **1** (wider/deeper/12-epoch config), **47** (real `openai-community/gpt2` `config.json` + `model.safetensors` through the *same* `params_from_state`/`load_weights_into_gpt`), **74**/**80** (fast-path-only comparisons). Scan results: 0 absolute paths, 0 `sys.path`, 0 `os.chdir`, 0 bare `except`, 0 `.cuda(`, 0 unseeded `torch.rand`; `hf_hub_download` appears only in the `else:` branch (**47**) plus a signature inspection that downloads nothing (**41**). Fast path is offline: fixtures are 985 B / 115 000 B / 69 B, all under 20 MB. |
| 9 | Strict ownership; module/test match `INTERFACES.md`; ruff + pytest; wrap-up equals inline | **PASS** | Module matches the three contracted names/signatures: `assign(left, right) -> nn.Parameter`, `download_and_load_gpt2(model_size, models_dir) -> tuple[dict, dict]`, `load_weights_into_gpt(gpt, params) -> None`; `params_from_safetensors`/`MODEL_CONFIGS`/`REPO_IDS` are additive and disclosed at cell 85. `ruff check` → **All checks passed!**; `pytest` → **21 passed**. Wrap-up cell **86** imports the module under distinct names and proves equality: `{'reader returns the same tree': True, 'reader keeps the token table': True, 'loaded logits match inline': True, 'head is tied to the table': True, 'assign returns a Parameter': True}` / `all checks pass: True`, plus the three library refusals printed verbatim at **87**. Only the three `owned_files` were authored (`gpt2.py` 07:04:28, `test_gpt2.py` 07:04:52, notebook during the author window); `book1/__init__.py` (06:59:27) predates the author claim → not touched by the author. |
| 10 | `books/` and governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` holds only the 3 read-only PDFs, mtimes untouched. Governance mtimes unchanged: `INTERFACES.md` 12-12 22:17, `STYLE_GUIDE.md` 12-12 23:43, `AGENTS.md` 12-12 13:22, `pyproject.toml` 12-12 13:22, `CURRICULUM.md` 12-12 13:21, `common.py`/`test_common.py` 12-11. `artifacts/tmp/m07_05_pretrained_weights/` **does not exist** (clean); the only `artifacts/tmp` entry belongs to another task (`m10_02_batching_throughput`). |

**Result: 10/10 PASS.**

---

## Quoted-number cross-check (all against refreshed stdout)

| Cell | Quoted claim | Executed stdout | Match |
| ---: | :--- | :--- | :--- |
| 2 | `torch: 2.15.0+cpu` / `device: cpu` / `FAST_DEMO: True` | identical | ✅ |
| 2 | `context: 16 \| emb: 32 \| heads: 4 \| layers: 2` | identical | ✅ |
| 2 | `batch: 8 \| stride: 4 \| epochs: 6 \| lr: 0.01` | identical | ✅ |
| 4 | `characters: 965` / `vocabulary size: 69` / `tokens: 199` | identical | ✅ |
| 4 | `first 10 ids: [8, 42, 38, 27, 56, 20, 3, 5, 28, 56]` | identical | ✅ |
| 4 | `first 8 tokens: 'The lighthouse keeper counts the boats . Before'` | identical | ✅ |
| 6 | `inputs/targets shape=(8, 16), dtype=torch.int64` | identical | ✅ |
| 6 | `windows: 46 \| batches per epoch: 5` | identical | ✅ |
| 6 | `first six targets: [40, 38, 61, 56, 66, 14]` | identical | ✅ |
| 8 | `parameters: 28192` / `logits (8,16,69)` / `state_dict names: 37` | identical | ✅ |
| 10 | `13.2389 … 3.4293` (6 epoch losses all quoted) | identical, all 6 | ✅ |
| 14 | `entries: 37` / `numbers in the dict: 30400` / `shared… 2208` | identical; `69×32 = 2208` verified | ✅ |
| 17 | `before any step, state entries: 0` / `after one step…: 2` | identical | ✅ |
| 17 | `param_groups keys: [...]` (12 names) | identical | ✅ |
| 20 | `382503` bytes / `optimizer tensors saved: 36` | identical | ✅ |
| 23 | `14.6905` → `526.6905` (Δ `512.0 = 16×32`) | identical; Δ checked | ✅ |
| 26 | both `map_location` spellings → `cpu`, `same values: True` | identical | ✅ |
| 29 | `max logit difference: 0.0` / `optimizer entries: 36 == 36` | identical | ✅ |
| 32 | `train() mode identical: False` / `eval() mode identical: True` | identical | ✅ |
| 39 | `requires_grad: False/True` / grad `[2.0, 2.0, 2.0]` / storage `False` | identical | ✅ |
| 42 | `huggingface_hub version: 2.7.0` / `accepts repo_id: True … cache_dir: True` | identical | ✅ |
| 48 | `115000` bytes / `tensors in file: 28` / settings dict | identical; `37−2×4−1 = 28` verified | ✅ |
| 53 | `file tensors: 28` / tree `['b','blocks','g','wpe','wte']` / `wte: (69, 32)` | identical | ✅ |
| 56 | `(32, 96)` / `(96,)` / `Dimension out of range …` / `(32,128) → (128,32)` | identical | ✅ |
| 59 | `Shape mismatch. Left: (4, 2), Right: (32, 128)` | identical | ✅ |
| 65 | `-2.0316` → `20.7648` / `head shares the table: True` / `28192` | identical | ✅ |
| 72 | `names compared: 28` / `all values identical: True` / `[]` | identical | ✅ |
| 75 | `loaded model writes: 'The lighthouse keeper . the boats …'` / both `True` | identical | ✅ |
| 78 | `max logit difference: 1.9814` / `same argmax tokens: True` | identical | ✅ |
| 81 | `2.9128` / `20.6826` / `uniform guess ln(V): 4.2341` | identical; `ln(69) = 4.23411` | ✅ |
| 87 | 3 library `ValueError` messages verbatim | identical | ✅ |
| 88 | all wrap-up numbers (`382,503`, `37`, `30,400`, `28,192`, `2,208`, `36`, `0.0`, `115,000`, `28`, `(32,96)`, `1.9814`, `2.9128` vs `20.6826`, `all checks pass: True`) | identical | ✅ |

Additional factual claims verified by execution, not just quotation:

- **Cell 69 architecture caveat** — "This course's `TransformerBlock` uses a single-head token mixer, while OpenAI's GPT-2 splits attention into twelve heads." Probe: `type(gpt.trf_blocks[0].att)` → **`_SingleHeadAttention`**, and `src/from_scratch_lib/book1/modules.py:24` documents "a compact single-head causal self-attention". The disclaimer is **correct**, and it is the right thing to tell the reader before the `FAST_DEMO=False` path.
- **Cell 62 "promoted library version checks the flag up front"** — confirmed by cell 86/87: `library rejects a bias-free model: gpt must be built with cfg['qkv_bias']=True` (`gpt2.py:315-319`).
- **Prose citations** (advisory per rubric 5, checked anyway): 0.24 = "What exactly is inside a state_dict?", 0.25 = "Saving and reloading a model safely", 0.26 = "Migrating checkpoints with map_location", 6.14 = "Weight tying and parameter budgeting", 6.22 = "Loading and running a Qwen3 checkpoint" — all correct.

---

## Advisories (non-blocking — must not be treated as pass conditions)

- **A1 — forward link to an unauthored notebook.** Cell 88 links `m07_06_classification_finetuning.ipynb`, which does not exist on disk yet. `tasks/items/m07_06_classification_finetuning.json` exists with `status: queued` and the same `notebook_path`, so this is an intentional forward reference to the next task in the same module. The identical pattern exists in two other in-flight notebooks (`09_reasoning_rl/m09_05_logprob_refinement.ipynb` → `m09_06_grpo.ipynb`; `10_deployment/m10_01_kv_cache_compile.ipynb` → `m10_02_batching_throughput.ipynb`), so it is the repo's established convention rather than a defect of this task. It resolves as soon as `m07_06` is authored. All five *backward* links (7.4, 0.24–0.26, 6.4, 6.22) resolve today.
- **A2 — one early `map_location` use.** Cell 22 calls `torch.load(..., map_location=DEVICE)` two cells before the dedicated `map_location` micro-lesson at 24–26. Not a rubric-4 failure: `map_location` is a *pre-taught* API (lesson **0.26 "Migrating checkpoints with map_location"** in the prerequisite `p0_08_save_load.ipynb`, and this notebook's own header says so), so cell 22 is not a first introduction, and the dedicated toy-tensor micro-lesson is present. If a future revision wants strict "micro-lesson before *every* use" ordering, move cells 24–26 above 22.
- **A3 — loss race has no full-path implementation.** Cell 80's `else:` branch prints a note ("full path: the same comparison runs on the published checkpoint") instead of computing the race; cell 81's prose correctly phrases it as something *worth running*. The load-bearing `else:` paths — real download + real file read through the same loader — are complete and correct at cell 47, so rubric 8 stands. A future revision could compute the all-`else` comparison or reword the printed line to "would run".
- **A4 — hard-coded success literal.** Cell 77 prints `"skipping one tensor raised no error: True"` as a literal rather than a derived value. The statement is nonetheless true (the cell completes without raising, and it is the silence that is being demonstrated), but a derived form (e.g. wrapping the load in `try/except` and printing the exception name) would be more robust against future edits.
- **A5 — cosmetic stdout fragmentation.** Cells 19 and 41 store stdout as two stream fragments (a flush boundary around the `import huggingface_hub` / `torch.save` boundary), e.g. `file:` then ` lantern_keeper_full.pth …`. The concatenation matches the quoted block character-for-character; no content is lost. Harmless unless a downstream consumer assumes one stream object per cell.
- **A6 — two definition cells print nothing.** Cells 44 (32 lines) and 50 (38 lines) define functions without printing, so there is no output to quote; each is followed by a substantive walkthrough (45, 51) and immediately exercised by the next cell (47, 52). Within the "40-line hard ceiling", but a one-line smoke call would make them self-verifying.

---

## Ownership / hygiene confirmation

- QA wrote only: `tasks/reviews/m07_05_pretrained_weights.md` (this file) and refreshed notebook outputs via `nb_tool.py execute` (allowed).
- QA made **no** edits to notebook prose/code cells, `src/`, `tests/`, `books/`, `PROGRESS.md`, `pyproject.toml`, or `INTERFACES.md`.
- A QA probe file created while reproducing the cell-88 exercise (`artifacts/checkpoints/m07_05_pretrained_weights/lantern_keeper_with_counter.pth`) was removed after verification; the checkpoint directory is back to exactly what a fresh notebook execution produces (`device_tag.pth`, `lantern_keeper_full.pth`, `stale_probe.pth`).
- `artifacts/tmp/m07_05_pretrained_weights/` remains absent.

---

## VERDICT: PASS

10/10 rubric points pass. Execution is clean and 6.7× inside the runtime budget, every quoted number matches a fresh execution, every gotcha and every unexecuted solution reproduces, the promoted module matches `INTERFACES.md` and passes `ruff` + 21 `pytest` cases, and the wrap-up proves module/inline equality bit-for-bit. The six advisories above are improvements, not blockers.

Transition: `review → ready_to_integrate`.

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m07_05_pretrained_weights` | **PASS** | Markdown cells [0, 8, 12, 18] only (4 of 89) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | None blocking |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_05_pretrained_weights.ipynb --require-executed` → PASS.
- Rewrites (5 links): `part0_pytorch_foundations/08_save_load.ipynb` → `../01_learning/m01_03_regression_batches.ipynb`; labels `2.4 Train, validation, and test splits` (cells 0, 8, 12, 18) and `state_dict` (cell 0).
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `state_dict` (owner `m01_03_regression_batches`) reminder + link at cells 0, 8 and 12; `safetensors.torch` (owner `m06_06_qwen3_model`) link to `../06_transformers/m06_06_qwen3_model.ipynb` preserved.
- Preservation: All pre-existing non-M0 links preserved (including `m06_04`, `m06_06`, `m07_04`, `m07_06`).
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
