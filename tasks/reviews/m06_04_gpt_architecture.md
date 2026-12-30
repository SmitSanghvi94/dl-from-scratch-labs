# QA Review — `m06_04_gpt_architecture` (M6.4 Decoder-Only GPT)

- **Task:** `m06_04_gpt_architecture` · module **M6** · book `b1` · **PDF pages 139–172** (printed **117–150**), chapter 4 §4.6–4.8
- **Notebook:** [`06_transformers/m06_04_gpt_architecture.ipynb`](../../06_transformers/m06_04_gpt_architecture.ipynb) — **72 cells (48 Markdown / 24 code)**, kernel `llm-reasoning-lab`, executed top-to-bottom on CPU
- **Task flags:** `promoted_module: src/from_scratch_lib/book1/gpt.py`, `test_file: tests/book1/test_gpt.py`, `requires_fast_demo: false`, `attempts: 1/2` (first QA round)
- **QA reviewer:** `qa-m06-04` — did not author this notebook. Freshness: `author_history[-1] = author-wf20-m06_04_gpt_architecture` ≠ reviewer id. Claimed `2026-12-12T23:16:04Z` (`review → in_review`).
- **Scope:** all 10 rubric points; full CPU execution, `validate --require-executed`, `stats`, `read-outputs`; an independent fresh-process replay of all **24** code cells diffed byte-for-byte against stored stdout; verbatim replay of all **7** runnable `<details>`/exercise snippets; **40+** quoted numbers and every one of the **14** `Watch out` gotchas re-run (plus 4 counterfactual probes behind prose claims); `INTERFACES.md` / ruff / ruff-format / pytest / wrap-up module-vs-inline check plus an independent construction probe of the promoted classes; PDF fidelity + originality n-grams; ownership, scratch, offline, device, header-page and link audits.
- **Write scopes used:** refreshed notebook outputs (`nb_tool.py execute`) + this report only. No notebook prose/code edits, no `src/`, `tests/`, `books/`, `PROGRESS.md`, governance, or git operations. No `artifacts/tmp/m06_04_gpt_architecture/` was created.
- **Result:** **PASS — 10/10.** Routed to `ready_to_integrate`; six non-blocking advisories in §7 (no code change required; A1 is a one-line prose tightening).

---

## 1. Measured runtime, validation, stats

| Check | Command | Result |
| :--- | :--- | :--- |
| Execution | `uv run python scripts/nb_tool.py execute 06_transformers/m06_04_gpt_architecture.ipynb --device cpu --timeout 60` | `EXECUTED … in 6.2s (device=cpu, timeout/cell=60s)`, exit 0; wall clock incl. `uv` startup **7.4 s** |
| Validation | `uv run python scripts/nb_tool.py validate … --require-executed` | `PASS 06_transformers\m06_04_gpt_architecture.ipynb (kernel=llm-reasoning-lab, code=24, cells=72)` |
| Stats | `uv run python scripts/nb_tool.py stats … --json` | JSON below |
| Outputs | `uv run python scripts/nb_tool.py read-outputs …` | 24 code cells, `execution_count` **1–24 contiguous**; **0 tracebacks**; cell 11/55 are class/function definitions that print nothing (walkthroughs 12 / 56); cells 20/30/45/67 are single-comment starter cells (executed trivially, so `--require-executed` passes) |
| Independent replay | fresh process, all 24 code cells `exec`'d in order, stdout diffed vs stored | **0 mismatches, 0 exceptions** → deterministic |
| Solutions | all 4 lesson `<details>` solutions + 3 book exercises replayed verbatim | **7/7 byte-exact** |
| Promoted module | `uv run ruff check src/from_scratch_lib/book1/gpt.py tests/book1/test_gpt.py` | `All checks passed!` (exit 0) |
| Formatting (advisory) | `uv run ruff format --check …` | `1 file would be reformatted` (gpt.py:132 `nn.ModuleList` one-liner; advisory A2 — `ruff check` is clean and the rubric gates on `ruff check`) |
| Promoted tests | `uv run pytest tests/book1/test_gpt.py -q` | **47 passed** (exit 0; 47 dots, 47 collected) |

```json
{
  "total_cells": 72,
  "markdown_cells": 48,
  "code_cells": 24,
  "markdown_words": 9438,
  "avg_words_nontrivial_markdown": 196.6,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 24,
  "tracebacks": 0,
  "has_fast_demo": false,
  "stub_markers": [],
  "path": "06_transformers\\m06_04_gpt_architecture.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

Budget: **6.2 s ≪ 60 s** on CPU, zero tracebacks, exit 0. Cell 1 runs `set_seed(123)` then `DEVICE = get_device()` and prints `torch: 2.15.0+cpu` / `device: cpu` exactly as `STYLE_GUIDE.md` §3 requires; QA forced `cpu` through `LLM_LAB_DEVICE=cpu`. `has_fast_demo: false` matches the manifest's `requires_fast_demo: false`; the executed path is fully offline and tiny (see §6).

### Depth floors (`STYLE_GUIDE.md` §5), measured per lesson

| Lesson | cells | Markdown words¹ | non-starter code cells | `Watch out` | `<details>` | starter | diagram |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- |
| 6.12 Decoder-only GPT: architecture and shapes (cell 3) | 3–21 | 2063 | 5 (5, 8, 11, 14, 17) | 3 (6, 9, 18) | 1 (21) | 20 | cell 3 |
| 6.13 Token and positional embeddings (cell 22) | 22–31 | 1072 | 3 (23, 25, 27) | 3 (24, 26, 28) | 1 (31) | 30 | cell 22 |
| 6.14 Weight tying and parameter budgeting (cell 32) | 32–46 | 1577 | 4 (33, 36, 39, 42) | 3 (34, 40, 43) | 1 (46) | 45 | cell 32 |
| 6.15 Generating text from an untrained GPT (cell 47) | 47–68 | 1860 | 6 (49, 52, 55, 58, 61, 64) | 5 (50, 53, 59, 62, 65) | 1 (68) | 67 | cell 47 |
| Wrap-up + library check (cells 69–71) | 69–71 | 494 | 1 (70) | – | 1 (book exercises) | – | 0 |

¹ Fenced code/diagram blocks and inline code removed, so this under-counts versus `stats` (`9438`). Totals: **≥ 2000 words** (floor 1600 for 4 lessons), **4 ASCII diagrams** (floor 3, ≥ 1 per lesson: cells 3, 22, 32, 47), **14 `Watch out` callouts** (floor 1/lesson), **5 `<details>`** (4 lesson solutions + wrap-up book exercises), **exactly 4 starter cells** (20, 30, 45, 67), **0 stub markers**, no `$` in any Markdown cell (nothing to unbalance). All four required lesson headings appear verbatim at cells **3, 22, 32, 47**. Longest code cells: 33 lines (cell 1 setup), 32 (cell 70 library check), 30 (cell 5), 29 (cell 39) — under the 40-line hard ceiling and each walked through (cells 2, 69/71, 6, 40).

---

## 2. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed`: `PASS (kernel=llm-reasoning-lab, code=24, cells=72)`; all 72 cells parse; 4 starter cells are pure comment stubs; `execution_count` 1–24 contiguous. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | **6.2 s** (wall 7.4 s), exit 0, `tracebacks: 0`; cell 1 prints `torch: 2.15.0+cpu` / `device: cpu`; independent fresh-process replay of all 24 cells reproduces stored stdout with **0 mismatches / 0 exceptions**. The `try/except` sites (5, 17, 27, 64) deliberately print the real messages and catch only the specific exception type. |
| 3 | Every `required_lessons` item present, incremental depth, no rushed tail, no stubs, no >40-line wall | **PASS** | Headings at **3 / 22 / 32 / 47** = the four manifest titles verbatim. 2063 / 1072 / 1577 / 1860 words, 5 / 3 / 4 / 6 code cycles — tail lesson is the richest (6 code cycles, 5 gotchas). `stub_markers: []`; longest code cell 33 lines, **nothing over 40**; class cells 11 (27) and 5 (30) justified by line-by-line walkthroughs 12 / 6. |
| 4 | `owned_gap_apis` micro-lesson before production use; `referenced_gap_apis` reminder + working link | **PASS** | `nn.ModuleList`: paragraph 4 → toy 5 (`0` vs `40` params, `state_dict`, container-call failure) → walkthrough 6, before first production use 11. **weight tying**: diagram + paragraph 32 → toy 33 (`is` identity, `data_ptr`, `.data` near-miss) → walkthrough 34, before production use 42. **`.unsqueeze(0)`**: paragraph 48 → toy 49 → walkthrough 50, before generation 58. **`.tolist()`**: paragraph 51 → toy 52 → walkthrough 53, before generation 58. Referenced `nn.Embedding` reminder + resolvable link to M6.2 in cell 22 (and header 0); `torch.argmax` reminder + resolvable link to M1.2 in cell 47. Every one is taught **before** the chapter code that needs it. |
| 5 | Walkthroughs accurate; claims about executed behaviour/output match stdout; concrete reproducing gotchas | **PASS** | All 20 non-starter code cells are followed by a walkthrough (setup 1→2, 5→6, 8→9, 11→12, 14→15, 17→18, 23→24, 25→26, 27→28, 33→34, 36→37, 39→40, 42→43, 49→50, 52→53, 55→56, 58→59, 61→62, 64→65, 70→69/71). Every digit-bearing quoted block matches replay (§3); **14/14** gotchas reproduce in-cell with the real message/value; the 2 prose-only counterfactuals (cells 34, 50) and the 2 tying claims (cell 43) were independently reproduced. One architectural wording imprecision in cell 12 (dropout sites) is advisory A1 — its mechanism is book-faithful (b1 Exercise 4.3) and the notebook's own Exercise C prints where dropout actually lives. |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | 6.12: takeaway/try-it **19**, starter **20**, solution **21**. 6.13: **29 / 30 / 31**. 6.14: **44 / 45 / 46**. 6.15: **66 / 67 / 68**. 4 takeaways, 4 "Try it yourself", exactly 4 starter stubs, 5 `<details>` (4 solutions + wrap-up book exercises). All 7 runnable snippets replay byte-exactly. |
| 7 | Fresh original prose, ASCII diagrams on flow changes, balanced renderable LaTeX | **PASS** | 4 aligned diagrams at shape/flow changes (3 full pipeline, 22 two embedding tables, 32 untied-vs-tied budget, 47 generation loop). Originality vs `b1` PDF 139–172: **0 shared 8-grams**, longest shared word run **5** words (`each token vector into a`) — no copied sentences. No `$` anywhere, so no unbalanced LaTeX. |
| 8 | Artifact I/O via `get_artifacts_dir()`, device via `get_device()`, `FAST_DEMO = True` and faithful `else:` both valid | **PASS** | Only artifact I/O is `get_artifacts_dir("fixtures/book1_gpt") / "tiny_corpus.txt"` [1] (356 B deterministic corpus, same loader role as a real text asset, read back through the same `build_vocab`/`SimpleTokenizerV2` path); `set_seed(123)` + `DEVICE = get_device()` [1]; no `.cuda()`, `sys.path`, `os.chdir`, absolute path, bare `except:`, or network symbol anywhere. `requires_fast_demo: false` per the manifest and the notebook needs no download, so no `FAST_DEMO`/`else:` pair is required; `gpt2_config` [39] demonstrates the full-scale arithmetic without materialising the model (observation A4). |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md`, pass ruff + pytest, inline match | **PASS** | `INTERFACES.md` §`book1/gpt.py`: `GPTModel(cfg)` mapping `(B,T)` int64 → `(B,T,V)` float32 with `cfg` keys `vocab_size/context_length/emb_dim/n_heads/n_layers/drop_rate/qkv_bias` + `tie_embeddings`; `count_parameters(model, trainable_only=False)`; `@torch.no_grad() generate_text_simple(model, idx, max_new_tokens, context_size)` — module matches exactly (independently constructed: 2-D/int64/context/vocab guards, tied head `is` the token table, `parameters()` de-duplicates). `ruff check` clean, `pytest` **47 passed**. Wrap-up [70] loads the inline `state_dict` into the promoted class and prints `parameter names identical: True`, `library matches inline bit-for-bit: True`, `count_parameters agrees: True`, `tie_embeddings flag ties the head: True`, `tied variant parameter count: 27552`, `promoted generation matches: True`. `book1/__init__.py` (mtime predates the claim) does not export the new names — Integrator's job. |
| 10 | `./books/` and governance untouched; `artifacts/tmp/<task>/` cleaned | **PASS** | Author window `22:33:31–22:50:08Z` (local `04:03:31–04:20:08`) contains only the two owned non-notebook files: `src/from_scratch_lib/book1/gpt.py` (04:07:47) and `tests/book1/test_gpt.py` (04:13:46); `book1/__init__.py` 04:02:17 predates the claim. No governance/`scripts/`/`PROGRESS.md`/other-task file changed; `books/` mtimes 12-11/12-12; no `artifacts/tmp/m06_04_gpt_architecture/` existed. Notebook mtime is QA's own refresh. |

---

## 3. Cross-checked numbers — quoted vs executed (40+ checks)

Every value below was matched against `read-outputs`; the independent replay reproduced each cell's stdout byte-for-byte, and all seven `<details>`/exercise snippets were executed verbatim.

| Cell | Quote | Executed value | Match |
| ---: | :--- | :--- | :--- |
| 1 / 2 | `torch: 2.15.0+cpu`, `device: cpu`, corpus `356`, vocabulary `57`, full `model_config` dict | same dict | ✔ |
| 5 / 6 | plain-list params `0`; `nn.ModuleList` params `40`; keys `['layers.0.weight', …]`; `layers in the ModuleList: 2`; `Module [ModuleList] is missing the required "forward" function`; `(2, 4)` | same; `2 × (4·4 + 4) = 40` re-derived | ✔ |
| 8 / 9 | ids `(2, 4)` int64; positions `(4,)`; embeddings `(2, 4, 32)`; block `(2, 4, 32)`; norm `(2, 4, 32)`; logits `(2, 4, 57)`; shifted `True` | same | ✔ |
| 14 / 15 | logits `(2, 4, 57)`; blocks `2`; parameter tensors `29`; six named children incl. `trf_blocks: ModuleList` | same; per-block tensor count measured **12** each, `2 + 24 + 2 + 1 = 29` | ✔ |
| 17 / 18 | `one token past the limit -> sequence of 17 tokens exceeds context_length 16`; `float token ids -> RuntimeError | Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int` | same | ✔ |
| 21 solution | `blocks: 3`, `logits: (2, 4, 57)` | byte-exact | ✔ |
| 23 / 24 | words `['the','cat','sat','on','the','mat']`; ids `(1, 6)`; token vectors `(1, 6, 32)`; position rows `(6, 32)`; same word at 0 and 4 `True` | same | ✔ |
| 25 / 26 | same word, positions 0 and 4 `False`; short sentence reuses first three rows `True` | same | ✔ |
| 27 / 28 | position table `(16, 32)`; `position one past the table -> index out of range in self` | same (`IndexError`) | ✔ |
| 31 solution | `token vectors all equal: True`; `with positions, all equal: False` | byte-exact | ✔ |
| 33 / 34 | 7 booleans around `head.weight = table.weight` and the `.data` near-miss | same; `parameters()` sees 2 objects sharing 1 storage, `same_object: False` | ✔ |
| 36 / 37 | `1,824` / `512` / `25,152` / `64` / `1,824` / total `29,376` / `6.21%` | same; `57·32`, `16·32`, `12,576×2`, `1,824/29,376 = 6.21%` re-derived | ✔ |
| 39 / 40 | one block `7,084,800`; token table `38,597,376`; positions `786,432`; twelve blocks `85,017,600`; separate `163,000,320`; tied `124,402,944`; 12 out-proj biases `9,216`; `621.80 MB`; book variant `163,009,536`; tying saves `147.24 MB` | same; `4·768² + (768·3072+3072) + …` re-derived; book's `163,009,536` matches PDF 142 | ✔ |
| 42 / 43 | tied tensor `True`; `29,376` → `27,552`; tied grad == emb grad + head grad `True`; `state_dict entries: 29 unique parameters: 28`; overcount `1,824` | same; difference `1,824 = 57·32`; logits of tied copy `==` untied `True` (independent probe) | ✔ |
| 46 solution | `before: 29,376`; `after: 27,552`; `saved: 1,824`; `saved at float32: 7.1 KB` | byte-exact; `1,824·4/1024 = 7.125` | ✔ |
| 49 / 50 | `(3,)` → `(1, 3)`, `values unchanged: True` | same; `unsqueeze` twice silently gives `(1, 1, 3)` (counterfactual reproduced) | ✔ |
| 52 / 53 | scores tensor; `tensor([[1]])`; `[1]`; `[[4, 9, 2]]`; editing the list leaves `[[1.0, 2.0]]` | same; largest score `1.9112` is the second entry | ✔ |
| 58 / 59 | start `[49, 13, 42]`; generated `[49, 13, 42, 29, 51, 54, 16, 53, 42, 55, 6]`; length `11`; `'the cat sat mat to words falls warm sat writes The'`; repeat `True` | same; `3 + 8 = 11` | ✔ |
| 61 / 62 | top probability `0.0418`; uniform `0.0175`; `2.38×`; `[29]` vs `[29]` | same; `1/57 = 0.01754`, `0.0418·57 = 2.38` | ✔ |
| 64 / 65 | input length `19`; output length `21`; `without the crop -> sequence of 19 tokens exceeds context_length 16` | same; `19 = 16 + 3`, `19 + 2 = 21` | ✔ |
| 68 solution | ids `[49, 14, 24, 9, 44, 53]`; `'the dog it before slept warm'`; `identical runs: True` | byte-exact | ✔ |
| 70 / 71 | names identical, bit-for-bit, count agrees, tie flag, `27552`, promoted generation matches — plus every wrapped-up total (`29,376`, `7,084,800`, `163,000,320`, `124,402,944`, `0.0418/0.0175`, `2.38`) | same | ✔ |
| 71 ex. A | `attention: 2,359,296`; `feed-forward: 4,722,432`; `ratio: 2.0` | byte-exact; `4·768²` and `8·768² + 4·768` re-derived | ✔ |
| 71 ex. B | one block `12,592,128`; separate `406,188,032`; tied `354,724,864` | byte-exact; `4·1024²`, `8·1024² + 4·1024` re-derived | ✔ |
| 71 ex. C | `['drop_emb', 'trf_blocks.0.drop_shortcut', 'trf_blocks.1.drop_shortcut']` | byte-exact (independently re-listed from `model.named_modules()`) | ✔ |

**Gotcha ledger — all 14 `Watch out:` callouts re-checked.** Proven by the cell above them: 6 (plain list hidden from PyTorch: `0` params — also verified `.to()` does not move its layers), 9 (off-by-one `arange(1, T+1)` keeps `(2,4,32)` and raises nothing but changes values, `True`), 18 (float ids → the real `nn.Embedding` `RuntimeError`), 24 (same id → identical vector, why order must be injected), 26 (window-relative positions lose absolute placement), 28 (`IndexError: index out of range in self` one row past the table), 34 (`.data =` shares storage but keeps two `Parameter` objects; measured: `parameters()` yields 2, optimizer applies the **sum** of both grads to the one buffer, `torch.allclose(..., True)`), 40 (`124M` vs `163M` are the same architecture, measure before comparing), 43 (`state_dict` names over-count a tied tensor by `1,824`), 50 (`unsqueeze` twice silently adds a second leading axis, `(1,3) → (1,1,3)`), 53 (`.tolist()` is a value-only copy; editing the list leaves the tensor unchanged), 59 (untrained ids are valid but meaningless), 62 (`argmax` of softmax == `argmax` of logits for greedy — measured `[29]` both times; a filter would change that), 65 (crop keeps the newest tokens, so the prompt can silently fall out of the window).

---

## 4. PDF fidelity spot-check and originality

| Notebook claim | PDF evidence (`b1`) | Verdict |
| :--- | :--- | :--- |
| Cells 3/8/11/14: decoder-only pipeline = tok emb + pos emb → dropout → n× block → final norm → bias-free head, `(B,T,V)` logits | PDF 139–141 (fig. 4.15 architecture; listing 4.7 `GPTModel` with `tok_emb`, `pos_emb`, `drop_emb`, `trf_blocks`, `final_norm`, `out_head` bias-free) | faithful; the notebook deliberately uses `nn.ModuleList` instead of the book's `nn.Sequential` and teaches it as the gap API |
| Cell 39/40: GPT-2-small surrogate (`50,257` vocab, `1,024` ctx, `768` width, `12` heads, `12` layers), untied `163,009,536`, tied 124-million headline, `621.8 MB` | PDF 142 (`163,009,536`), 143 (weight tying, `124,412,160`), 144 (`621.83 MB` at 4 bytes/param) | faithful; the notebook's library block is bias-free, so it prints `163,000,320` / `124,402,944` and then adds the book's twelve `768`-wide out-projection biases (`9,216`) to land exactly on the book's `163,009,536` — the variant difference is explained, not hidden |
| Cells 47–65: generation = crop to window → forward → last-position logits → softmax → argmax → append; greedy; untrained model emits gibberish | PDF 144–149 (fig. 4.16–4.18, listing 4.8 `generate_text_simple` with `idx[:, -context_size:]`, `logits[:, -1, :]`, softmax, `argmax(keepdim=True)`, `torch.cat`; p. 149 untrained output is gibberish) | faithful |
| Cell 62: softmax is monotonic, so greedy `argmax` over logits and probabilities agree | PDF 147 ("the softmax step is redundant … we could apply torch.argmax to the logits tensor directly and get identical results") | faithful, and measured in-cell (`[29]` / `[29]`) |
| Cell 71 book exercises A/B/C: per-module parameter split (Exercise 4.1), GPT-2 medium by extrapolation (4.2), the three dropout sites (4.3) | PDF 143 (Exercise 4.1), 144 (Exercise 4.2 GPT-2 medium `1,024`/`24`/`16`), 149 (Exercise 4.3, "three distinct places … embedding layer, shortcut layer, and multi-head attention module") | faithful; exercises are freshly worded and their expected outputs all reproduce |

**Header pages:** task manifest `PDF 139–172` / `printed 117–150`; PDF 139 carries printed page `117` and the offset holds through PDF 172 → printed `150` (checked at PDF 141/142/143/144/146/147/149: printed 119–127). Header cell 0 states `Printed pages: 117–150 · PDF pages: 139–172` and `Module: M6` exactly.

**Originality:** notebook Markdown (≈9,438 words, fences/inline code stripped) vs the cited `b1` PDF 139–172 slice → **0 shared 8-grams**, longest shared word run **5** words (a generic fragment, `each token vector into a`). Only canonical API/attribute names and quoted PyTorch messages coincide. All analogies ("one scored position at a time", "one tensor, two names", "the vocabulary is the budget", "a short program around a long stack") are freshly written.

---

## 5. Gap APIs, promotion, and the wrap-up library check

- **`nn.ModuleList`** — cells 4→6, before production use at 11. Toy measures `0` vs `40` params, empty vs indexed `state_dict`, `len`, container-call failure, and stacked output `(2, 4)`.
- **weight tying** — cells 32→34, before production use at 42. Toy measures object identity, `data_ptr` storage, row equality, and the `.data` assignment near-miss (independently re-measured: 2 Parameters, 1 storage, optimizer adds both gradients to that one buffer).
- **`.unsqueeze(0)`** — cells 48→50, before generation at 58.
- **`.tolist()`** — cells 51→53, before generation at 58.
- **referenced** — `nn.Embedding` (reminder + M6.2 link, cell 22), `torch.argmax` (reminder + M1.2 link, cell 47); both links resolve.
- **Promotion** — `GPTModel(cfg)` / `count_parameters` / `generate_text_simple` match `INTERFACES.md`; `ruff check` clean; `pytest` **47 passed**; wrap-up cell **70** imports the library, loads the inline `state_dict`, and prints identity, bit-for-bit logits, count agreement, the `tie_embeddings` flag (`27552`), and identical greedy generation. The inline class and module share attribute names, so a `state_dict` moves between them unchanged.

---

## 6. Ownership, offline, artifacts, device, links

- **Ownership:** author window `22:33:31–22:50:08Z` (local `04:03:31–04:20:08`) contains only `src/from_scratch_lib/book1/gpt.py` (04:07:47) and `tests/book1/test_gpt.py` (04:13:46) — the two owned non-notebook files. No `books/`, governance, `scripts/`, `PROGRESS.md`, `pyproject.toml`, `INTERFACES.md` or other task's files were touched. `book1/__init__.py` (04:02:17) predates the claim and does not export the new names (Integrator's job).
- **Offline:** the executed path performs no network access — grep finds **0** occurrences of `http://`, `https://`, `hf_hub_download`, `requests`, `urllib`, `safetensors`, `huggingface`, or absolute paths in the notebook; the only corpus is the 356 B fixture written under `get_artifacts_dir("fixtures/book1_gpt")` and read back through `build_vocab`/`SimpleTokenizerV2`.
- **Device / seeding:** `set_seed(123)` + `DEVICE = get_device()` in cell 1, both printed; every random draw that reaches output is seeded (`manual_seed` at 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13); tensors/models moved with `.to(DEVICE)` / `device=DEVICE`; no `.cuda()`, `sys.path`, `os.chdir`, bare `except:`.
- **Artifacts:** the only I/O location is `get_artifacts_dir(...)` [1]; `artifacts/tmp/m06_04_gpt_architecture/` never existed and QA created no scratch there.
- **Links:** 7 distinct relative targets; **6 resolve** (`m06_01_self_attention.ipynb`, `m06_02_transformer_block.ipynb`, `../01_learning/m01_02_mlp_multiclass.ipynb`, `../02_training/m02_02_regularization.ipynb`, `../02_training/m02_03_normalization_init.ipynb`, `../07_llm_pipeline/m07_01_tokenization.ipynb`). The single miss is the wrap-up forward pointer to the not-yet-authored `m06_05_qwen3_primitives.ipynb` (queued, wave 12) — advisory A3, established repo convention.

---

## 7. Advisories (non-blocking)

1. **Cell 12 dropout wording.** "…one of the three dropout sites in a GPT — the embedding, the attention weights, and the shortcut paths — and `cfg["drop_rate"]` configures all of them here." The imported M2.3 `TransformerBlock` has only `drop_shortcut` (no attention-weight dropout; `modules.py` `_SingleHeadAttention`: "no dropout"), so this model's dropout modules are exactly `['drop_emb', 'trf_blocks.0.drop_shortcut', 'trf_blocks.1.drop_shortcut']` — as the notebook's own Exercise C prints. The sentence restates `b1` Exercise 4.3 and cell 15 already discloses the compact single-head block, so this is wording, not an invented output: tighten to "…and `cfg["drop_rate"]` feeds every dropout site this model actually has (embedding + shortcut)". Same class as `m06_02` advisory A8.
2. **`ruff format --check`** would collapse `gpt.py:132-134` (`nn.ModuleList(...)` one-liner). `ruff check` is clean and the rubric gates on it; a formatting pass can ride along with any later edit. (Prior reviews treated format-only diffs as advisory/cleared.)
3. **Wrap-up forward link** `m06_05_qwen3_primitives.ipynb` does not resolve yet (M6.5 is queued). Established repo convention accepts forward pointers; every prerequisite and every `referenced_gap_apis` target resolves.
4. **No `FAST_DEMO` branch** (`has_fast_demo: false`) although sibling M6 notebooks ship one. The manifest sets `requires_fast_demo: false` and the notebook needs no download (tiny deterministic corpus, arithmetic-only GPT-2 extrapolation), so rubric 8's "when required" condition is not triggered; the full-scale config is shown as `gpt2_config` [39] without being instantiated.
5. **Code-cell sizes:** cell 1 is 33 lines and cell 70 is 32 (setup and library check), cells 5 (30) and 39 (29) also exceed the 25-line target — all under the 40-line hard ceiling and each fully walked through (2 / 69+71 / 6 / 40).
6. **Cell 40 "the rest is the vocabulary"** rounds: of the `77,982,720` non-block parameters, the token+position tables are `77,194,752`; the final-norm `1,536` and position table are folded into "the vocabulary" in prose. Magnitude claim (`more than five times a block`, `5.45×`) is exact; advisory only.

---

## 8. Verdict

**VERDICT: PASS — 10/10 rubric points.**

The notebook validates as `nbformat` 4.5 with kernel `llm-reasoning-lab`, executes top-to-bottom on CPU in **6.2 s** (wall 7.4 s) with zero tracebacks and exit 0, replays deterministically (0/24 stdout mismatches, 0 exceptions), and teaches all four required lessons at real depth (2063 / 1072 / 1577 / 1860 words, 5/3/4/6 code cycles, richest tail lesson). Every `owned_gap_api` has a toy-tensor micro-lesson before production use and both `referenced_gap_apis` carry reminders with resolving links; all 40+ cross-checked numbers, all 14 gotchas, and all 7 solution/exercise snippets reproduce byte-exactly; prose is 100 % original against PDF 139–172; ownership, offline, device, artifact, scratch, header-page and link hygiene are clean. The promoted module matches `INTERFACES.md` exactly, passes `ruff check` + **47** pytest tests, and reproduces the inline model bit-for-bit in the wrap-up cell.

Six advisories (§7) are non-blocking; A1 (cell 12 dropout wording) is a one-line prose tightening that can ride along with any later revision.

### Transition

- `review → in_review` claim by `qa-m06-04` at `2026-12-12T23:16:04Z`.
- `in_review → ready_to_integrate` with `--review-report tasks/reviews/m06_04_gpt_architecture.md --verified-cmd "qa execute+validate+rubric" --duration 6.2`.
- Notebook execution measured during QA: **6.2 s** (wall 7.4 s incl. `uv` startup).
