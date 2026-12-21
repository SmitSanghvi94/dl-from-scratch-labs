# QA Review — `m07_02_dataset_embeddings` (M7.2 Sliding Windows, Embeddings, and Positions)

- **Task:** `m07_02_dataset_embeddings` · module M7 · book `b1` · PDF pages 57–71 (printed 35–49)
- **Notebook:** `07_llm_pipeline/m07_02_dataset_embeddings.ipynb` (54 cells, 33 Markdown / 21 code, kernel `llm-reasoning-lab`)
- **Author:** `author-wf7-m07_02_dataset_embeddings` (claimed 2026-12-12T11:34:20Z → review 11:59:12Z, 7.0 s)
- **QA reviewer:** `qa-wf7-m07_02_dataset_embeddings` (fresh and independent — `author_history[-1] = author-wf7…`, claim 2026-12-12T12:00:56Z → `in_review`)
- **Promoted module / test:** `src/from_scratch_lib/book1/data.py` · `tests/book1/test_data.py`
- **PDF slice audited:** `b1` pp. 57–71 — confirmed by the dump: p. 57 is printed page 35 ("2.6 Data sampling with a sliding window"), p. 63 is "2.7 Creating token embeddings", p. 65 is "2.8 Encoding word positions", p. 70–71 is the chapter Summary (printed 48–49). Page range matches the manifest.
- **Write scope used:** refreshed notebook outputs (`nb_tool.py execute`, allowed for QA) + this report. **No** notebook prose/code, `src/`, `tests/`, `books/`, governance or `__init__.py` edits; no `git` run; any harness scripts were written outside the repo (system temp) and no `artifacts/tmp/m07_02_dataset_embeddings/` was created.
- **QA session duration:** **735 s** (measured claim 2026-12-12T12:00:56Z → 12:13:11Z; the transition at 12:13:34Z recorded `duration_sec: 735.0`).

---

## 1. Mechanical results

### 1.1 Execution — rubric 2

```
uv run python scripts/nb_tool.py execute 07_llm_pipeline/m07_02_dataset_embeddings.ipynb --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\07_llm_pipeline\m07_02_dataset_embeddings.ipynb in 6.3s (device=cpu, timeout/cell=60s)
exit code: 0
WALL_SECONDS: 7.7          # includes `uv` interpreter start-up
```

Determinism: four further executions measured **5.6 / 5.5 / 5.6 / 5.6 s** (walls 6.7 s and below). Concatenated
stdout is **byte-identical** across runs (SHA-256 of all cell stdout concatenated:
`3fd1770d207771e42a5cf74293400deec481c83635bd9808c79097971d6addba` both runs). Only the *chunk boundaries* of the
`stdout` stream messages differ (cells 36/43/45/51 split their print stream differently), which is the same known
`print`-buffering effect documented in the `m07_01` review (obs. 4); concatenated text, and therefore every quoted
value, is identical.

21/21 code cells executed, **0 tracebacks**, output set refreshed by QA and re-validated afterwards.
**Runtime: 6.3 s** notebook-reported / 7.7 s wall → 9.5× headroom under the 60 s budget. Two intended exceptions
(`RuntimeError` on stacking a short window, cell 11; `IndexError` on position 4 / id 6 / float ids, cells 25/41) are
caught by design and printed as one-line messages — stdout, not tracebacks.

### 1.2 Schema — rubric 1

```
uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_02_dataset_embeddings.ipynb --require-executed
PASS 07_llm_pipeline\m07_02_dataset_embeddings.ipynb (kernel=llm-reasoning-lab, code=21, cells=54)
```

Re-validated after every execution: **PASS**, exit 0. `nbformat` 4.5, `kernelspec.name = llm-reasoning-lab`,
`language_info.python`, no raw-JSON corruption (the notebook round-trips through `json.load`/`json.dump`).

### 1.3 `stats --json` snapshot — rubric 3

```json
{
  "total_cells": 54,
  "markdown_cells": 33,
  "code_cells": 21,
  "markdown_words": 7750,
  "avg_words_nontrivial_markdown": 234.8,
  "details_blocks": 4,
  "starter_code_cells": 3,
  "executed_code_cells": 21,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "07_llm_pipeline\\m07_02_dataset_embeddings.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

### 1.4 Depth floors — independently re-counted from the cell list

| Floor | Required | Measured |
| :--- | ---: | :--- |
| Markdown words, total | ≥ 2000 (5 lessons) | **7,750** (`stats`; 8,005 by raw regex including fences) |
| Lesson headings present | 3/3 | cells **2** (7.5), **21** (7.6), **34** (7.7) |
| Markdown words per lesson | ≥ 1600 / ≥ 120 per concept | **2,765 / 1,686 / 2,040** (wrap-up 1,093) |
| Code cycles per lesson (md→code→md) | ≥ 2 | **7 / 4 / 5** — 7.5: 3,5,7,9,11,14,16; 7.6: 23,25,27,29; 7.7: 36,39,41,43,45 |
| ASCII diagrams | ≥ 3, ≥ 1/lesson | **3** — cells **2** (stream/window), **21** (id→table→vector), **34** (token+position addition) |
| `> **Watch out:**` callouts | ≥ 1/lesson | **6 / 4 / 5** — 7.5: 4,6,8,12,15,17; 7.6: 24,26,28,30; 7.7: 37,40,42,44,46 |
| Key Takeaway + Try it yourself | 1/lesson | **(18), (31), (47)** |
| Starter code cells | exactly 1/lesson | **19, 32, 48** — each exactly `# Your code here` |
| `<details>` solutions | ≥ 1/lesson (+ wrap-up) | **20, 33, 49** + book-exercise solution in **53** |
| Code-cell length | 5–25 target, 40 hard ceiling | cell **3 = 44** (fixture string; justified in cell 4) and **51 = 42** (imports + 8 checks; justified in cell 52); all other 19 cells ≤ 23 lines |
| Stub markers | 0 | **0** (`stub_markers: []`; grep for `TODO`/`FIXME`/`pass  # implement` → 0) |
| Tail lesson not rushed | — | 7.7 is the **second-largest** lesson (2,040 words, 5 code cells, 2 JIT micro-lessons, 5 gotchas) |

---

## 2. Offline `FAST_DEMO` proof — rubric 8

`FAST_DEMO = True` (cell 1) builds the corpus fixture under `get_artifacts_dir("fixtures/book1_dataset_embeddings")`
and the faithful `else:` branch downloads the real `the-verdict.txt` and switches the tokenizer to GPT-2 BPE through
`get_gpt2_encoding()`.

Independent proof (harness outside the repo, fresh **empty** `TIKTOKEN_CACHE_DIR`, `HTTPS_PROXY`/`HTTP_PROXY`/`ALL_PROXY
= http://127.0.0.1:9`, `NO_PROXY=""`), all 21 code cells re-executed in order with network primitives replaced by raisers:

```
offline exec errors: none
NETWORK ATTEMPTS: {'connect': 0, 'create': 0, 'urlretrieve': 0, 'tiktoken_get_encoding': []}
real get_gpt2_encoding calls outside the notebook patch: 0
tiktoken cache files after run: 0
fast path offline: True
```

So the fast path performs **no socket connect, no download, no `tiktoken.get_encoding`, and no call to the real
GPT-2 encoding loader**; the cache directory stays empty. The `else:` branch is complete and semantically faithful
(real GitHub corpus URL; `get_gpt2_encoding()`; `vocab_size = tokenizer.n_vocab`), and cell 50/51 correctly avoids
calling it by temporarily patching the module attribute inside `try/finally`, restoring it afterwards (verified in
cell 51's source; the executed `factory batches: True` proves the patch works).

Artifact I/O: everything goes through `get_artifacts_dir()`; no absolute path, no `sys.path`, no `os.chdir`, no bare
`except:`, no `.cuda()`. Fixture: `artifacts/fixtures/book1_dataset_embeddings/the-verdict.txt` — **1,140 bytes** on
disk because `Path.write_text` writes Windows CRLF; it contains **1,129 characters** (11 newlines expanded), and
text-mode `open()` translates them back, so the quoted `characters: 1129` is exact for the string the pipeline uses.
The synthetic story itself (an original clockmaker vignette) is offline-created and deterministic.

Device seeding: cell 1 calls `set_seed(123)`, `DEVICE = get_device()` and prints `torch: 2.15.0+cpu` / `device: cpu`;
cell 23 reseeds explicitly before the quoted embedding weights. `DEVICE` is resolved and printed, and the notebook
has no `.cuda()` / no device-specific tensor (all tensors are CPU by construction); this matches the accepted
`m07_01` convention (review obs. 6) — advisory A8.

---

## 3. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` PASS (54 cells / 21 code, exit 0) after every execution; `nbformat` 4.5; kernel spec/display correct. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s when `requires_fast_demo` | **PASS** | 6.3 s (wall 7.7 s), exit 0, 21/21 cells, `tracebacks: 0`; four repeat runs 5.5–5.6 s with identical concatenated stdout (§1.1). The three intended errors (cells 11/25/41) are caught and printed as one-line stdout. |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stubs, no >40-line undigested wall | **PASS** | Headings 2 / 21 / 34; 2,765 / 1,686 / 2,040 words; 7 / 4 / 5 code cycles; 6 / 4 / 5 gotchas; tail lesson 7.7 is second-largest; `stub_markers: []`; only cells 3 (44, fixture data) and 51 (42, 8-check wrap-up) exceed 40 lines and both are explicitly justified in cells 4 and 52. |
| 4 | Every `owned_gap_api` has a toy-tensor JIT micro-lesson before production use; every `referenced_gap_api` has a reminder + working link | **PASS** | `iter()`/`next()` → md 13 / toy code 14 / walkthrough 15 (before first loader use 16); `nn.Embedding` → 22 / 23 / 24 (before 27); implicit broadcasting → 35 / 36 / 37 (before the real addition 41/45); positional embeddings → 38 / 39 / 40 (before 41). Referenced: `torch.arange` reminder + link in 0 and 38 → `../part0_pytorch_foundations/02_tensors.ipynb` exists (24 `arange` / 36 `int64` mentions); `DataLoader` reminder + link in 0 and 13 → `../part0_pytorch_foundations/06_data_loaders.ipynb` exists (53 `DataLoader` / 32 `Dataset` / 36 `drop_last` mentions). |
| 5 | Every non-starter code cell followed by an accurate line-by-line walkthrough whose cited shapes/numbers match actual stdout, with a concrete gotcha | **PASS** | **16/16** quoted output fences reproduce character-for-character against live stdout; **4/4** `<details>` expected-output blocks reproduce when executed (`# Your code here` exercises at 20/33/49 and the book exercise at 53); **143/143** independent claim checks pass (§4); every executing code cell has a cell-specific gotcha; every gotcha claim re-run (§5). One book-derived conceptual sentence is imprecise for causal attention — advisory A1, no executed claim depends on it. |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | 7.5: KT/Try-it 18, starter 19, solution 20; 7.6: 31 / 32 / 33; 7.7: 47 / 48 / 49; plus the wrap-up book exercise with its own `<details>` solution in 53. `starter_code_cells: 3`, `details_blocks: 4`. |
| 7 | Fresh original prose (no verbatim passages), ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | Prose (code/headings stripped) = 5,551 words; **0 shared 6/7/8/10-grams** with `b1` pp. 57–71; longest shared run = **5 words** ("shifted by one position we"). The synthetic story is entirely new (not the book's *The Verdict*). Diagrams 2/21/34; LaTeX: **0** `$` delimiters → nothing unbalanced. The book-exercise *title* is an 8-word match — advisory A3. |
| 8 | Artifact I/O uses `get_artifacts_dir()`; device uses `get_device()`; `FAST_DEMO = True` and faithful `else:` both valid when required | **PASS** | §2: `set_seed(123)` + `get_device()` + both prints in cell 1; fixture and full-mode corpus both under `get_artifacts_dir()`; fast path proven offline (0 connects / 0 downloads / 0 `tiktoken` calls / 0 cache files); `else:` branch is the complete real configuration; no absolute paths, `.cuda()`, `sys.path` or `os.chdir`. |
| 9 | Strict file ownership; promoted module/test match `INTERFACES.md`, pass ruff + pytest, and match the inline implementation | **PASS** | ruff `All checks passed!` (exit 0); pytest **29 passed** (exit 0); signatures exact (§6); wrap-up cell 51 asserts module ≡ inline on 3 configurations plus factory signature and batching → **8/8 `True`**; `assert all(checks.values())` executes. INTERFACES line 82's window-count expression is a documentation bug, documented by the module and pinned by the tests — advisory A2 (author action: escalation request for the Orchestrator). |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | §7: `artifacts/tmp/` has **0 entries** (no `m07_02_dataset_embeddings/` dir); books mtimes 2026-12-11 (predate the claim); governance/`__init__.py` mtimes predate the author claim; only the notebook (QA-refreshed outputs), `book1/data.py` and `tests/book1/test_data.py` were written in the author window. |

**Score: 10/10 PASS — `VERDICT: PASS`.**

---

## 4. Claim ledger — every quoted number re-measured

A harness outside the repo re-executed all 21 code cells from source in a fresh namespace, compared every quoted
` ```text ` fence with the captured stdout, executed every solution block, and re-derived every count/index/width
claim with `len()`, slicing, or a fresh re-computation. Summary:

```
exec errors: none
QUOTED OUTPUT FENCES compared: 16 | matched: 16 | mismatched: 0
SOLUTION BLOCKS compared: 4 | matched: 4 | mismatched: 0
CHECK SUMMARY: 143 checks, 143 PASS, 0 FAIL
```

Representative cross-checks (quoted → measured, all exact):

| Cell | Claim | Measured |
| ---: | :--- | :--- |
| 4 | `characters: 1129`, `vocabulary size: 151`, `tokens: 250`; first 12 ids; first 7 decoded tokens | `len(corpus_text)=1129`, `build_vocab` size 151 (2 specials + 149 corpus tokens), `len(token_ids)=250`, `[23,11,3,111,17,14,129,39,29,129,107,118]`, `"The Clockmaker ' s Map In the"` |
| 6 | `x: [23, 11, 3, 111]`, `y: [11, 3, 111, 17]`, shift `True`; 4 loop lines | identical; `y[:-1] == x[1:]`; loop lines `[23]→11 … [23,11,3,111]→17` |
| 8 | 4 decoded `---->` lines | identical, including `"The Clockmaker '" ----> 's'` |
| 12 | `246 / 246 / 247`; `62 / 62 / 62`; `4` inputs vs `3` targets at start 246; first/last window; `244`, `248`, `249`; `RuntimeError` text | all exact; last window `[13,22,4,95] / [22,4,95,136]`; error text matches character-for-character |
| 15 | toy batch `[41,87,12,63,9,55]`, `StopIteration`, restart identical | identical |
| 17 | `(8, 4)` int64 inputs/targets; row 0; shift `True`; `7` batches, `8` / `(6, 4)` with `drop_last=False` | identical (62 // 8 = 7, remainder 6) |
| 24 | `(6, 3)` weight, exact seed-123 values, id 3 lookup `[-0.4015, 0.9666, -1.1481]`, `True` | identical (all 18 floats, 4-dp) |
| 26 | float-ids `RuntimeError` text; id-6 `IndexError: index out of range in self` | identical |
| 28 | `(151, 16)`, `(8, 4, 16)`, `True`, `True`, `largest id 139`, `32` ids | identical; `inputs.numel() = 32` |
| 30 | probe `[[7,3,7,3]]`, `True/True/True`, `(1, 4, 16)` | identical |
| 37 | `(2,1,3)+(1,4,3)→(2,4,3)`, `(3,)`, `(2,3)`, broadcast `RuntimeError` text | identical; `(2,3)+(3,)` == same triple in both rows |
| 40 | `(4,)` int64, `(4,16)`, `[0,1,2,3]`, 4 rows | identical |
| 42 | `(8,4,16)`, unsqueeze `True`, position-4 `IndexError` | identical |
| 44 | `(16,)`, `(8,4,16)`, `True`, `True`, `False`, `False` | identical; silent-broadcast position blindness reproduced |
| 46 | 4 shapes + `[23, 11, 3, 111]` | identical |
| 52 | 8 `True` lines, exact names | identical (8/8 `True`) |
| 20 | solution: `124`, inputs `[107,118,4]`, targets `[118,4,26]`, `True` | identical (`ceil(247/2) = 124`) |
| 33 | solution: `(2,2,2)`, `torch.float32`, `True` | identical |
| 49 | solution: `False`, `False` | identical |
| 53 | book exercise: `124 / 15 / (8,2)` and `121 / 15 / (8,8)` | identical |

---

## 5. Gotcha / behavioural claim re-execution (every `Watch out`)

| Cell | Claim | Independent measurement | Result |
| ---: | :--- | :--- | :--- |
| 4 | fixture written only when absent, so editing `CORPUS_TEXT` changes nothing until the file is deleted | code is `if FAST_DEMO and not corpus_path.exists(): corpus_path.write_text(...)`; fixture text == inline story; path is exactly `artifacts/fixtures/book1_dataset_embeddings/the-verdict.txt` | ✓ |
| 6 | target of the last input lives one step outside `x` (dataset returning the same window would train an echo) | `x[1:]` target `17` occurs only in `y`; `y[:-1] == x[1:]` | ✓ |
| 8 | decoding normalises spacing, so a character-level `==` would fail; token-level round trip holds | `decode(stream) != corpus_text`; `"Clockmaker's"` → `Clockmaker ' s`; `encode(decode(ids)) == encode(corpus_text)` | ✓ |
| 12 | the `+1` form creates one short-target window that fails `torch.stack` | stride 1: exactly one short target window, at start **246** (`len=3`); `torch.stack` raises the quoted `RuntimeError`; stride 4: no short window (the cell's main text already says the extra window appears only when `(n−L) % stride == 0`) | ✓ |
| 15 | a `DataLoader` is not itself an iterator; `next(loader)` raises `TypeError` | measured `TypeError: 'DataLoader' object is not an iterator` (exact) | ✓ |
| 17 | a batch is a `list`, a dataset item is a `tuple`; `drop_last=False` keeps one `(6, 4)` tail | measured `list` vs `tuple`; 7 vs 8 batches; tail `(6, 4)` | ✓ |
| 24 | id 3 is the **fourth** row; a 6-row table has ids 0–5 | `embedding(3) == weight[3]`; id 6 raises `IndexError` (cell 25) | ✓ |
| 26 | float ids and out-of-range ids are two different hard errors | `RuntimeError` (scalar types) / `IndexError` measured byte-for-byte | ✓ |
| 28 | 140 rows are not enough although the first batch's max id is 139; the vocab can produce 150 | `max(token_ids) = 150`; id 150 occurs in the stride-4 windows; a 140-row `nn.Embedding` raises `IndexError` on id 150 | ✓ |
| 30 | the token table is position-blind (same id → same vector at any position) | `probe[0,0] == probe[0,2]`, `probe[0,1] == probe[0,3]`, id 7 ≠ id 3 | ✓ (executed part) |
| 30/34 | *additional sentence:* "self-attention … is itself order-agnostic; two ids that swap places produce a permuted version of the same tensor" | Measured permutation equivariance with identity-projection attention: **unmasked → True (max |diff| 0.0000)**; **causal (the `INTERFACES.md` contract for `book1/attention.py`) → False (max |diff| 0.3901)**. The phrase "the next module" reflects the book's chapter order, not the course order (M6 transformers precedes M7; the next notebook is `m07_03_pretraining`). | advisory **A1** — conceptual, not an executed claim; the book makes the same simplification (p. 65/67) |
| 37 | `(2,3)+(3,)` succeeds silently and adds the same triple to every row; `(2,3)+(2,)` fails | both measured: rows both `[10,20,30]`; `RuntimeError` text exact | ✓ |
| 40/42 | a 4-row position table cannot describe position 4; failure is an `IndexError` at lookup, not a broadcast error | `pos_layer(torch.arange(5))` → `IndexError: index out of range in self` | ✓ |
| 44 | a single `(16,)` position vector broadcasts across every slot, silently erasing position information although the shape matches | `(8,4,16)` shape equals the correct sum; positions 0/2 (same id) become **equal** with the scalar, **different** with the table | ✓ |
| 46 | the position part stays `(4,16)`; broadcasting reuses it instead of copying | shapes printed; cell 41's `torch.equal` against the explicit `unsqueeze(0)` is `True` | ✓ |

---

## 6. Promoted module / test — rubric 9 detail

```
uv run ruff check src/from_scratch_lib/book1/data.py tests/book1/test_data.py
All checks passed!                                   exit 0
uv run pytest tests/book1/test_data.py -q
.............................                        [100%]   exit 0  (29 passed)
```

`INTERFACES.md` §`book1/data.py` vs the live module (re-measured with `inspect.signature`):

| Contract item | Expected | Measured |
| :--- | :--- | :--- |
| `GPTDatasetV1.__init__` | `(self, txt, tokenizer, max_length, stride) -> None` | identical; `txt` positional, other three positional as documented |
| `__len__` / `__getitem__` | `int` / `tuple[torch.Tensor, torch.Tensor]` | `len()` returns `int`; item is a 2-tuple of `int64` `(max_length,)` tensors |
| `create_dataloader_v1` | `txt, *, batch_size=4, max_length=256, stride=128, shuffle=True, drop_last=True, num_workers=0 -> DataLoader` | parameter names, order, keyword-only kinds and every default match; return annotation `DataLoader` |
| `len(dataset)` formula | INTERFACES line 82: `max(0, (n_tokens - max_length) // stride + 1)` | module: `max(0, ceil((n − L) / s))` = `max(0, (n − L − 1) // s + 1)` — **differs only when `(n − L) % s == 0`** |
| demo of the difference | — | 250 ids / L=4 / s=1 → module **246**, doc form **247**, and the doc form's start-246 window has only **3** target ids (cell 12); 8 ids / L=4 / s=4 → module **1**, doc form **2** (test lines 75–81, 84–92) |
| behavior | window count counts complete windows only | tests pin complete-window counts, `int64` shapes, one-position shift, both stream ends, `ValueError`/`TypeError` validation, factory signature/batching/`drop_last`/determinism, offline patched tokenizer |

The implementation is **correct** and is what the notebook teaches (lesson 7.5 exists precisely to show that the `+1`
form over-promises). The module docstring documents the INTERFACES discrepancy and the tests pin the relationship.
`INTERFACES.md` is Orchestrator-owned, so the fix is a governance correction, not an author edit → **advisory A2**
(and the author should file `tasks/requests/m07_02_dataset_embeddings.md` tagged `NEEDS_ORCHESTRATOR: true` on the
next pass so the correction is recorded; no silent divergence occurred — it is documented in three places).

Notebook wrap-up **51** (executed, `exec=21`) imports `from_scratch_lib.book1.data`, compares the library class with
the inline class on `(L,S) = (4,1), (4,4), (3,2)` for window counts **and** every input/target tensor, checks the
factory's parameter names with `inspect`, and builds the factory loader through a temporary offline tokenizer patch
inside `try/finally`, comparing every batch to a hand-built loader. Output: **8/8 `True`**, then
`assert all(checks.values())` — the module genuinely equals the inline implementation.

---

## 7. Originality and fidelity vs `b1` pp. 57–71 — rubric 7

The slice covers §2.6 (sliding windows, dataset/loader, Exercise 2.2), §2.7 (token embeddings), §2.8 (word positions)
and the Summary. Fidelity spot-checks: window-shift construction (`x`/`y` and the four growing contexts), the
`GPTDatasetV1` slicing loop, the `create_dataloader_v1` factory, the `torch.manual_seed(123)` 6×3 embedding table,
the id-3-is-the-fourth-row point, position-agnostic embedding + absolute positional table + broadcast addition — all
match the source's facts while being re-taught with new examples (a synthetic 250-id corpus, `(151,16)`/`(4,16)`
tables, head/target measurements, the silent-scalar-position bug).

Originality measurement (notebook Markdown vs PDF text, code fences, inline code and headings stripped; lowercased,
non-alphanumerics collapsed):

```
prose words: 5,551
shared 6-grams: 0    shared 7-grams: 0    shared 8-grams: 0    shared 10-grams: 0
LONGEST SHARED PROSE RUN: 5  ("shifted by one position we")
```

With headings/API signatures included, the only ≥8-word run is the book-exercise heading
`### Book exercise: data loaders with different strides and context sizes` (the book's "Exercise 2.2 Data loaders
with different strides and context sizes") → advisory **A3**; the exercise body itself is freshly written and its
numbers were re-measured. The synthetic story is original and not the book's *The Verdict* text.

---

## 8. Links

| Cell | Link | Resolves? |
| ---: | :--- | :--- |
| 0 | `m07_01_tokenization.ipynb` | ✅ exists |
| 0, 13 | `../part0_pytorch_foundations/06_data_loaders.ipynb` | ✅ exists (title "6 — Datasets and Efficient Data Loaders") |
| 0, 38 | `../part0_pytorch_foundations/02_tensors.ipynb` | ✅ exists (title "2 — Tensors: The Data Structure of Deep Learning") |
| 53 | `m07_03_pretraining.ipynb` | ❌ not authored yet — `m07_03_pretraining` is `queued` in the task queue. Accepted project convention for the next notebook in the wave (documented in the `m07_01` review, obs. 3; 1 of 6 links here). Advisory **A5**. |

---

## 9. Ownership and hygiene — rubric 10

| Check | Result |
| :--- | :--- |
| `artifacts/tmp/m07_02_dataset_embeddings/` | **absent**; `artifacts/tmp/` has 0 entries ✓ |
| Task-owned writes in the author window (11:34:20Z–11:59:12Z) | `07_llm_pipeline/m07_02_dataset_embeddings.ipynb` (mtime 12:01:08Z = QA's allowed execution refresh), `src/from_scratch_lib/book1/data.py` 11:40:24Z, `tests/book1/test_data.py` 11:41:06Z ✓ |
| `src/from_scratch_lib/book1/__init__.py` | 11:32:08Z — **predates** the author claim; untouched (Integrator-owned) ✓ |
| `book1/tokenizer.py` | 10:31:12Z — `m07_01`'s module, not touched by this task ✓ |
| `books/` | `b1`/`b2` 2026-12-11, `dl` 2026-12-12 13:13 (before the claim) — untouched ✓ |
| Governance (`AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `pyproject.toml`, `uv.lock`, `scripts/`) | mtimes 07:51–11:04Z, all **before** the author claim (11:34:20Z) — untouched ✓ |
| `tasks/items/m07_02_dataset_embeddings.json` | 12:00:56Z = `task_ctl.py claim` write, not an author edit ✓ |
| Fixture | `artifacts/fixtures/book1_dataset_embeddings/the-verdict.txt`, 1,140 B, written through `get_artifacts_dir()` (gitignored) ✓ |
| Absolute paths / `sys.path` / `os.chdir` / bare `except:` / `.cuda()` | 0 / 0 / 0 / 0 / 0 ✓ |
| No `git` run; no notebook/src/tests/governance edits by QA | ✓ |

---

## 10. Non-blocking advisories (no fix required for this transition)

1. **A1 — cells 30 and 34, self-attention wording.** "self-attention (the next module) is itself order-agnostic …
   two ids that swap places produce a permuted version of the same tensor" is a condensation of the book's §2.8
   claim. Measured: permutation equivariance holds for **unmasked** attention (max |diff| 0.0000) but **not** for the
   causal mask that `INTERFACES.md` requires for `book1/attention.py` (max |diff| 0.3901), and "the next module"
   reflects book chapter order rather than course order (M6 again precedes M7; the next notebook is `m07_03`,
   pretraining). No executed claim depends on this sentence. Next prose pass: qualify it as "the unmasked attention
   mechanism" or point to the M6 causal-mask lesson, so the reader is not told that GPT-style attention ignores order.
2. **A2 — `INTERFACES.md` line 82 vs `book1/data.py`.** The documented count
   `max(0, (n_tokens − max_length) // stride + 1)` over-promises one short-target window whenever
   `(n_tokens − max_length) % stride == 0`; the module implements the complete-window count that the notebook proves
   (246 vs 247 on the fast path) and the tests pin. Implementation is correct; the Orchestrator should correct
   line 82, and the author should record the escalation in `tasks/requests/m07_02_dataset_embeddings.md`.
3. **A3 — book-exercise title (cell 53)** reproduces the book's Exercise 2.2 title (8 words). Re-word the heading on
   the next pass; the prompt and solution are already fresh.
4. **A4 — cross-notebook duplicated sentence.** Cell 4's "The code below it is the part to read." is identical to
   `m07_01` cell 19's phrasing (and the surrounding "cell is mostly fixture data … 25-line target" sentence is
   near-identical). Generic boilerplate, not a copied PDF passage, but worth de-duplicating for prose freshness.
5. **A5 — forward link** `m07_03_pretraining.ipynb` (cell 53) does not exist yet; accepted wave convention.
6. **A6 — JIT code cells 14 (9 lines), 36 (13), 39 (9)** sit slightly above the 2–8-line micro-lesson target; they are
   one idea each and print shape/dtype, so the requirement is met in substance.
7. **A7 — starter cells 19/32/48 were left with execution counts** (empty `# Your code here`). Executing a stub is
   harmless and `validate` accepts it; the contract only says a starter cell *may* stay unexecuted.
8. **A8 — `DEVICE` is printed but no tensor is moved** (`.to(DEVICE)`). The notebook creates no model/GPU tensor, and
   the same convention was accepted in the `m07_01` review.

---

## 11. Verdict

**VERDICT: PASS** — 10/10 rubric points.

The notebook executes cleanly in **6.3 s** (wall 7.7 s, repeat runs 5.5–5.6 s) with zero tracebacks and
content-identical outputs; it is genuinely offline (0 sockets, 0 downloads, 0 `tiktoken` calls, empty cache); all
three required lessons are fully built (2,765 / 1,686 / 2,040 Markdown words, 7/4/5 code cycles, 3 ASCII diagrams,
6/4/5 reproducing gotchas, Key Takeaway + exercise + starter + `<details>` in every lesson); all four owned gap APIs
have toy-tensor micro-lessons immediately before first use and both referenced APIs have reminders with working
links; **16/16** quoted output fences, **4/4** solution blocks and **143/143** independent claim checks reproduce
exactly; the promoted module matches `INTERFACES.md` signature-for-signature, passes `ruff` and **29/29** `pytest`,
and the wrap-up cell proves module ≡ inline on three configurations plus the factory; prose is original against
`b1` pp. 57–71 (0 shared 6/7/8/10-grams, longest run 5 words); and ownership/scratch hygiene is clean. The only
measured imprecision is the book-derived self-attention sentence (advisory A1) plus the Orchestrator-owned
`INTERFACES.md` formula (A2); neither is an executed claim this task depends on.

**Transition:** `in_review → ready_to_integrate` with this report and the measured QA duration.

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m07_02_dataset_embeddings` | **PASS** | Markdown cells [0, 13, 38] only (3 of 54) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | None blocking |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_02_dataset_embeddings.ipynb --require-executed` → PASS.
- Rewrites (6 links): `06_data_loaders.ipynb`/`02_tensors.ipynb` → `../01_learning/m01_02_mlp_multiclass.ipynb` (§1.8) and `../01_learning/m01_01_neuron_classification.ipynb` (§1.0); labels `1.8 Training an MLP on handwritten digits` (cells 0, 13), `1.0 Tensors, computation graphs, and gradients` (cell 38), `torch.arange`, `DataLoader`, `Dataset`.
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `torch.arange` (owner `m01_01_neuron_classification`) reminder + link at cells 0 and 38; `DataLoader` (owner `m01_02_mlp_multiclass`) reminder + link at cells 0 and 13.
- Preservation: Pre-existing links to `m07_01_tokenization.ipynb` and `m07_03_pretraining.ipynb` preserved; no non-M0 local link lost.
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
