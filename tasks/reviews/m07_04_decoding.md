# QA Review — `m07_04_decoding` (M7.4 Decoding Strategies)

- **Task:** `m07_04_decoding` · module M7 · book `b1` · PDF pages 173–180 (printed 151–158, §5.3 "Decoding strategies to control randomness")
- **Notebook:** `07_llm_pipeline/m07_04_decoding.ipynb` (73 cells: 43 Markdown / 30 code, kernel `llm-reasoning-lab`)
- **Author of this attempt:** `author-wf24-m07_04_decoding` (in_progress 2026-12-13T01:09:08Z → review 01:23:24Z; manifest `last_duration_sec: 8.0`, `attempts: 1/2`)
- **QA reviewer:** `qa-wf24-m07_04_decoding` (fresh: `author_history[-1] = author-wf24…`; claim 2026-12-13T01:23:37Z → `in_review`)
- **Promoted module / test:** `src/from_scratch_lib/book1/generate.py` · `tests/book1/test_generate.py`
- **PDF slice audited:** `b1` pp. 173–180 (§5.3, Listing 5.4; 8 pages) — matches the manifest page range and the three required lessons.
- **Write scope used:** refreshed notebook outputs (`nb_tool.py execute`, the one write QA is allowed) + this report. **No** notebook prose/code, `src/`, `tests/`, `books/`, governance or `__init__.py` edits; **no** `git`. QA scratch lived in `artifacts/tmp/qa_m07_04/` and is **deleted** before the transition.
- **QA session duration:** ≈ **300 s** measured at transition (claim 2026-12-13T01:23:37Z → transition), CPU-only.

---

## 0. Verdict summary

| | |
| :--- | :--- |
| **Rubric score** | **10 / 10 PASS** |
| **Fast-path runtime** | **7.8 s** (wall 8.97 s), exit 0 |
| **Forced-offline runtime** | **9.4 s** (wall 10.82 s, proxies pointed at a dead port), exit 0 |
| **`FAST_DEMO=False` end-to-end** | **3.89 s**, 27/27 code cells, all library comparisons `True` |
| **`VERDICT`** | **PASS → `ready_to_integrate`** |

---

## 1. Mechanical results

### 1.1 Execution — rubric 2

```
uv run python scripts/nb_tool.py execute 07_llm_pipeline/m07_04_decoding.ipynb --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\07_llm_pipeline\m07_04_decoding.ipynb
         in 7.8s (device=cpu, timeout/cell=60s)      exit code 0      WALL_SECONDS 8.97
```

Forced-offline repeat (`HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY=http://127.0.0.1:9`, `NO_PROXY=""`):

```
EXECUTED … in 9.4s   exit code 0   WALL_SECONDS 10.82
```

30/30 code cells executed, `execution_count` 1–30 monotonic, **0 tracebacks**, **0 `output_type: error`**,
`stats` reports `tracebacks: 0`. Both the normal and the forced-offline run reproduce every quoted value
(cell-by-cell values below), so the page is deterministic and genuinely offline. `requires_fast_demo` is
`false` for this task; even so the run is ~6.5× under the 60 s budget.

The two intentional failures are caught and printed as one-line stdout:
cell 16 → 17 (`sequence of 17 tokens exceeds context_length 16`) and cell 28 → 29
(`bincount only supports 1-d non-negative integral inputs.`), each a specific `except ValueError` /
`except RuntimeError` with an explanation, as `STYLE_GUIDE.md` §4 allows.

### 1.2 Schema — rubric 1

```
uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_04_decoding.ipynb --require-executed
PASS 07_llm_pipeline\m07_04_decoding.ipynb (kernel=llm-reasoning-lab, code=30, cells=73)   exit 0
```

Independent strict check: `nbformat.validator.validate(...)` OK, **nbformat 4.5**, `kernelspec.name =
llm-reasoning-lab`, `language_info.name = python`; `json.load` round-trip succeeds (no raw-JSON corruption).

### 1.3 `stats --json` snapshot — rubric 3

```json
{
  "total_cells": 73,
  "markdown_cells": 43,
  "code_cells": 30,
  "markdown_words": 8050,
  "avg_words_nontrivial_markdown": 187.2,
  "details_blocks": 4,
  "starter_code_cells": 3,
  "executed_code_cells": 30,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "07_llm_pipeline\\m07_04_decoding.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

### 1.4 `read-outputs` spot sample (full transcript audited cell by cell)

```
[01] torch: 2.15.0+cpu · device: cpu · FAST_DEMO: True · context: 16 | emb: 32 | heads: 4 | layers: 2
[12] highest probability: 0.2307 · its id: 27 -> 'counts'
[22] T=0.5: entropy=1.5599 … T=2.0: entropy=3.8041 · softmax at T=0: tensor([nan, nan, nan, nan])
[30] counts: expected 230.7, observed 268
[38] k: 10 | threshold logit: 1.9075 · non-zero probabilities: 10 of 69
[48] T=1.0, p=0.9: 18 tokens kept · p=0.9 keeps 18 tokens where top-k=10 keeps 10
[52] inclusive: 18 tokens | mass: 0.9042 · strict: 17 tokens | mass: 0.8982
[64] padded shape: (2, 6) · row 0: 'The keeper <|endoftext|> <|endoftext|> <|endoftext|> <|endoftext|>'
[70] {'greedy': True, 'temperature': True, 'top_k': True, 'eos padding': True} · all equal: True
```

---

## 2. Ten-point rubric

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` PASS (code=30, cells=73); strict `nbformat.validator.validate` OK at 4.5; kernelspec `llm-reasoning-lab`; counts 1–30, 0 error outputs |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | execute **7.8 s** (wall 8.97 s, exit 0); forced-offline **9.4 s** (wall 10.82 s, exit 0); 0 tracebacks; deterministic across the two runs |
| 3 | Every `required_lessons` item present at full incremental depth, no rushed tail, no stubs, no >40-line wall | **PASS** | `## 7.12 Greedy decoding` [11], `## 7.13 Temperature and top-k sampling` [21], `## 7.14 Top-p sampling and repetition control` [47]; lesson words 1 084 / 2 319 / 2 530 (total 8 050); code cycles 3 / 9 / 9; max code cell 35 lines (setup [1], corpus [3]) — under the 40-line ceiling; `stub_markers: []`; tail lesson is the fullest, not rushed |
| 4 | Every `owned_gap_apis` toy JIT micro-lesson before production use; every `referenced_gap_apis` reminder + working link | **PASS** | `torch.multinomial` [24]→[25]→[26] before production [30]; `torch.bincount` [27]→[28]→[29] before [30]; `torch.topk` [32]→[33]→[34] before [38]; `torch.where` [35]→[36]→[37] before [38]. `.softmax` and `torch.argmax` reminders + links in [0]/[11] → `../01_learning/m01_02_mlp_multiclass.ipynb`, which teaches both (45 / 37 occurrences, its own JIT cells); 6/6 link targets resolve (only the future `m07_05` forward pointer misses — advisory A1). *Advisory A2: toy cells print values, not `shape`/`dtype`; [28] is 9 lines, one over the §7 2–8 target.* |
| 5 | Every non-starter code cell followed by an accurate walkthrough; behaviour claims reproduce, with concrete gotchas | **PASS** | Code→walkthrough pairs: [1→2], [3→4], [5→6], [7→8], [9→10], [12→13], [14→15], [16→17], [22→23], [25→26], [28→29], [30→31], [33→34], [36→37], [38→39], [40→41], [42→43], [48→49], [50→51], [52→53], [54→55], [56→57], [58→59], [60→61], [62→63], [64→65], [70→71] — all 27 non-starter code cells covered. All 8 `> **Watch out:**` callouts reproduce from the cell above: dropout wobble `2.049` [14], crop error `sequence of 17 tokens exceeds context_length 16` [16], `T=0` → `tensor([nan, nan, nan, nan])` [22], tie keeps `3 of 5` [40], seed 4/5 divergence [42], inclusive `0.9042` vs strict `0.8982` [52], probability penalty → `negative entries: 69 of 69` [58], shared break `(2, 3)` [62]. All 4 solution fences and the book-exercise fence reproduce verbatim (replay below) |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + `<details>` solution | **PASS** | [18] Key Takeaway + `### Try it yourself` → [19] `# Your code here` → [20] `<details>`; [44] → [45] → [46]; [66] → [67] → [68]. `details_blocks: 4` (three lesson solutions + the wrap-up book exercise [72]), `starter_code_cells: 3` |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced LaTeX | **PASS** | 3 aligned ASCII flow diagrams — greedy [11], top-k [21], top-p [47] (one per lesson). Originality: shared 8-word shingles with `b1` pp. 173–180 = **11**, and every one is the mandated `generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None)` signature; at k=20 **0** shared shingles; longest shared word run = that 18-token signature. 0 duplicate Markdown lines ≥ 60 chars; LaTeX balanced (1 display block, no odd `$`). Own fixture, own toy values, own analogies |
| 8 | `get_artifacts_dir()` I/O, `get_device()`, `FAST_DEMO` + faithful `else:` both valid | **PASS** | Only file I/O is the fixture at `get_artifacts_dir("fixtures/m07_04_decoding")` [3]; `DEVICE = get_device()` [1]; `set_seed(123)` before any randomness; no absolute paths, no `sys.path`, no `os.chdir`, no `.cuda()`, zero network calls. `FAST_DEMO = True` path verified; **`FAST_DEMO=False` executed end-to-end** (else config 32 ctx / 96 emb / 3 layers / 16 batch / 12 epochs) in 3.89 s with no error (details §4) |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, inline equality | **PASS** | `generate` signature and contract match `INTERFACES.md` lines 182–195 exactly (`temperature <= 0` greedy, `top_k` filters before sampling, finished rows pad with `eos_id`, `(B, T+max_new_tokens)` int64); `ruff check` **All checks passed!**; `pytest tests/book1/test_generate.py` **37 passed**; wrap-up cell [70] imports the library and compares it with the inline implementation under seeds 21/22 and two fresh `ScriptedModel`s → `all equal: True`; only the three `owned_files` were touched |
| 10 | `./books/` and governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` newest mtime 2026-12-12 13:13:14 (all predate the author window); `AGENTS.md` 12-12 13:22, `STYLE_GUIDE.md` 12-12 23:43, `INTERFACES.md` 12-12 22:17, `CURRICULUM.md` 12-12 13:21, `pyproject.toml`/`uv.lock` 12-12 13:22, `scripts/` 12-12 16:53, `.agents/roles` 12-11 19:32, `common.py`/`test_common.py` 12-11 19:25 — all predate the author claim (06:39:08 local). `src/…/generate.py` 06:41:11 and `tests/book1/test_generate.py` 06:41:57 fall inside the author window; the notebook 06:53:49 is this QA's mandated output refresh. `artifacts/tmp/m07_04_decoding/` **does not exist**; the only fixture is `artifacts/fixtures/m07_04_decoding/the-lantern-keeper.txt` (985 B, CRLF) |

---

## 3. Quoted-number cross-check (18 independent verifications, all exact)

Each row compares a Markdown walkthrough claim with the executed stdout of the cell before it.

| Walkthrough | Quoted | Actual stdout | |
| :--- | :--- | :--- | :--- |
| [2] | `context: 16 \| emb: 32 \| heads: 4 \| layers: 2`, `batch: 8 \| stride: 4 \| epochs: 6 \| lr: 0.01` | identical | ✅ |
| [4] | `characters: 965`, `vocabulary size: 69`, `tokens: 199`, first 10 ids `[8, 42, 38, 27, 56, 20, 3, 5, 28, 56]` | identical | ✅ |
| [6] | `inputs: shape=(8, 16) … int64 … cpu`, `windows: 46 \| batches per epoch: 5`, `[40, 38, 61, 56, 66, 14]` | identical | ✅ |
| [8] | `parameters: 30144`, `logits: shape=(8, 16, 69)`, `argmax … 43` | identical | ✅ |
| [10] | `epoch 1: mean loss 3.8847` … `epoch 6: … 1.5818` | identical | ✅ |
| [13] | `highest probability: 0.2307`, `id 27 -> 'counts'`, `0.1651 'climbs' / 0.1026 'closes' / 0.0697 'trims' / 0.0635 'writes'` | identical | ✅ |
| [15] | `train … False`, `eval … True`, `largest train-vs-eval difference: 2.049` | identical | ✅ |
| [17] | greedy sentence ×2, `identical: True`, `new ids: [27, 56, 60, 2, 14, 68, 56, 38, 27, 56, 20, 2]`, 17-token error text | identical | ✅ |
| [23] | `entropy=1.5599 / 2.7887 / 3.8041`, `T=0` → `tensor([nan, nan, nan, nan])` | identical | ✅ |
| [26] | `eight draws: [3, 2, 2, 3, 2, 2, 1, 2]`, `one draw: [2]` (index 2 five times, 3 twice, 1 once, 0 never) | identical | ✅ |
| [29] | `counts: [2, 0, 3, 1]`, `counts sum: 6`, bincount error text | identical | ✅ |
| [31] | `230.7/268`, `165.1/153`, `102.6/94`, `69.7/64`, `63.5/63` | identical | ✅ |
| [34] | `top values: [4.0, 3.1, 1.2]`, `top positions: [1, 3, 0]` | identical | ✅ |
| [37] | `mask: [True, False, True, False, True]`, `tensor([-1.0000, 4.0000, -1.0000, 3.1000, -1.0000])` | identical | ✅ |
| [39] | `threshold logit: 1.9075`, `[27, 24, 25, 61, 68, 56, 14, 39, 11, 3]`, `10 of 69`, `sum: 1.0`, `'counts' 0.2794` | identical | ✅ |
| [41] | `k=2 threshold: 4.0`, `3 of 5`, `[0.333, 0.333, 0.333, 0.0, 0.0]` | identical | ✅ |
| [49] | `18 / 4 / 5 / 69 tokens kept`, `one draw: 61 -> 'trims'` | identical | ✅ |
| [53] | `inclusive: 18 … 0.9042`, `strict: 17 … 0.8982` | identical | ✅ |

Further verified (same method, all exact): [43] sample strings + `hot equals greedy: False`; [51] seeds 1–3 strings;
[55] before/after top-five + `8 of 69` + argmax `','` → `'turn'`; [57] penalty strings; [59] `-0.5`, `69 of 69`,
`first six: [-0.495, -0.498, -0.183, -0.485, -0.499, -0.497]`; [61] `EOS_ID 0`, `(2, 2) [[8, 38], [8, 20]]`;
[63] `(2, 3)` + rows; [65] `(2, 6)` + `'counts turns ledger ledger'`; [71] `top_k must be at least 1, got 0`,
all-`True` dict, `all equal: True`; [72] wrap-up re-quotes. The `padded` row-0 claim "padded with three more eos ids"
is exact: 2 prompt ids + 1 first hit + 3 pads = 6.

### Unexecuted fences replay (QA harness, same seeded state)

```
cell 20 solution  -> 'The boats , trims the keeper counts the count in'                      ✅ exact
cell 46 solution  -> 'The keeper closes the ledger . The keeper counts the tower .'           ✅ exact
cell 68 solution  -> tokens kept: 2                                                           ✅ exact
cell 72 exercise  -> T=0.1: counts 0.9658, climbs 0.0339 · T=1.0: 0.2307/0.1651
                     T=5.0: 0.0328/0.0306 · 1000 draws: counts 45 climbs 24                  ✅ exact
```

---

## 4. Promoted module, in-line equality, and the full branch

**`INTERFACES.md` contract.** `book1/generate.py:88-97` is
`@torch.no_grad() def generate(model, idx, max_new_tokens: int, context_size: int, temperature: float = 0.0, top_k: int | None = None, eos_id: int | None = None) -> torch.Tensor`
— matches lines 182–195. Behaviour matches the contract: non-positive temperature is argmax-greedy
(`test_a_negative_temperature_is_treated_as_greedy`), top-k masks before the softmax, finished rows are
overwritten with `eos_id` on later steps, and the return is `(B, T + max_new_tokens)` `int64`
(`idx.to(torch.long)` on entry; four shape/dtype tests).

**Lint / tests.**

```
uv run ruff check src/from_scratch_lib/book1/generate.py tests/book1/test_generate.py
All checks passed!                                                   exit 0
uv run pytest tests/book1/test_generate.py -q
.....................................  [100%]   37 passed            exit 0
```

The test file imports from `from_scratch_lib.book1.generate` (never the notebook) and covers shapes/dtype,
unchanged prefix, non-mutation, gradient cleanliness, greedy equivalence to `generate_text_simple`,
seed determinism, top-k support, per-row EOS padding, window cropping, and every documented `ValueError`.
QA additionally re-ran the cell-71 claim: the inline loop with `top_k=0` fails (see advisory A3),
while the library raises the named `ValueError` shown in stdout.

**`FAST_DEMO=False` end-to-end.** Because the notebook hard-codes `FAST_DEMO = True` and QA may not edit
notebook code, QA re-executed the notebook's own cell sources with that single line flipped to `False`
(the `else:` config already in cell 1): **27/27 non-starter code cells completed in 3.89 s, no exception**,
config `32 / 96 / 4 / 3`, batch 16, 12 epochs, last epoch loss `1.0992`, greedy text
`'The keeper counts the count in the keeper counts the keeper counts the wick'`,
`padded shape: (2, 6)`, library comparisons `{'greedy': True, 'temperature': True, 'top_k': True, 'eos padding': True}`.
The full branch is therefore executable end-to-end, offline, on CPU — exactly what cell 2 promises.

---

## 5. Depth and teaching quality (qualitative)

- **Lesson 7.12** (cells 11–20, 1 084 Markdown words, 3 code cycles): greedy decoding as softmax→argmax, an
  ASCII shape flow, a determinism trap measured with dropout (`2.049`), and the context-crop error reproduced
  (`17` tokens). Ends with Key Takeaway, a "The boats" micro-exercise, a starter cell and a replaying solution.
- **Lesson 7.13** (cells 21–46, 2 319 words, 9 cycles): temperature formula and the `T=0 → nan` edge case, then
  four dedicated toy micro-lessons (`multinomial`, `bincount`, `topk`, `where`), the 1 000-draw frequency check,
  top-k masking with a measured `10 of 69`, the tie that keeps `3 of 5`, and mainstream sampling comparisons.
  Every code cell is 5–20 lines and read line by line afterwards.
- **Lesson 7.14** (cells 47–68, 2 530 words, 9 cycles): top-p via sort→cumsum→scatter with an ASCII flow, the
  inclusive/strict boundary measured as `18 / 0.9042` vs `17 / 0.8982`, a logit-scale repetition penalty with the
  before/after argmax flip, why the penalty must not go on probabilities (`69 of 69` negative), a scripted EOS model,
  the shared-`break` batch-truncation bug (`(2, 3)`), and the padded per-row `generate` (`(2, 6)`) — note this
  deliberately fixes the book's own `break` at Listing 5.4 rather than copying it.
- **Anatomy / links:** header [0] has module/source/pages, hook, prerequisites (M7.3, M6.4, M1.2), three
  "What you will learn" entries, the new-features table, and previously-learned features; setup [1]; wrap-up
  library-check pair [69]/[70]/[71]; final Markdown wrap-up [72] with next-notebook pointer and one
  freshly-worded book exercise inside `<details>`. 0 stub markers, 0 verbatim prose passages.
- **Cross-check with the PDF slice:** coverage of §5.3 is complete and faithful (greedy revisit, temperature
  scaling, multinomial/bincount sampling, top-k with `-inf` masking, modified `generate` with `eos_id`), while all
  wording, toy numbers, corpus, diagrams and exercises are original. The one shared 18-word string is the
  interface-mandated signature.

---

## 6. Advisories (non-blocking)

1. **A1 — Forward link (cell 72).** `m07_05_pretrained_weights.ipynb` does not exist yet (`m07_05` is `queued`).
   This is the repo-wide convention for next-notebook pointers (M7.2→M7.3, M8.2→M8.3, M9.x, M10.1 all do the
   same); the manifest exists and the link resolves once M7.5 lands. No action for the author.
2. **A2 — JIT toy cells (cells 25, 28, 33, 36).** `STYLE_GUIDE.md` §7 asks each toy micro-lesson to print
   `shape`/`dtype`; these four print values only. Cell 28 is also 9 lines against the 2–8 target. Teaching value
   is intact; a future polish pass could add `print(t.shape, t.dtype)`. Not a rubric-4 failure: all four
   micro-lessons exist, are on toy tensors, and precede first production use.
3. **A3 — Cell 71 wording.** "instead of letting a later `torch.topk` fail with an unrelated message" — the
   inline loop with `top_k=0` actually fails one line later at `torch.where`
   (`RuntimeError: The size of tensor a (69) must match the size of tensor b (0) at non-singleton dimension 1`);
   `torch.topk(k=0)` itself returns `(1, 0)` without error. The point (inline fails with an unrelated message)
   holds; only the named call is imprecise. Prose-only, no stdout contradiction.
4. **A4 — Cell 51 wording.** "stays inside the `18`-token nucleus at every step": `18` was measured on the
   initial row, and nucleus size varies per step. Every sampled token is inside its own step's nucleus by
   construction, so the sentence is true but loose. Prose-only.
5. **A5 — Integration note.** `src/from_scratch_lib/book1/__init__.py` does not yet export `generate`. That file is
   Integrator-owned and the author correctly left it alone; the Integrator should add `generate` to the imports
   and `__all__` when wiring `book1/generate.py`.

---

## 7. Ownership and hygiene audit (no `git` used)

- Author writes inside its window (2026-12-13T01:09:08Z–01:23:24Z = 06:39:08–06:53:24 local): `src/from_scratch_lib/book1/generate.py` 06:41:11 and `tests/book1/test_generate.py` 06:41:57 only — both in `owned_files`.
- The notebook's 06:53:49 mtime is this QA's `nb_tool.py execute` refresh (QA's allowed write); no prose/code was edited.
- Untouched: `books/` (newest 12-12 13:13), `AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `pyproject.toml`, `uv.lock`, `scripts/`, `.agents/roles/`, `common.py`, `tests/test_common.py`, `__init__.py` files. `PROGRESS.md`'s 06:47:18 write corresponds to the concurrent `m11_01_graph_neural_networks` integration, not this task.
- `artifacts/tmp/m07_04_decoding/` does not exist (clean); the only new artifact is the 985-byte offline fixture `artifacts/fixtures/m07_04_decoding/the-lantern-keeper.txt`, written through `get_artifacts_dir()`. QA scratch `artifacts/tmp/qa_m07_04/` deleted after the audit.

---

## 8. Verdict

```
VERDICT: PASS
```

All ten rubric points pass; every quoted executed value, every `<details>` solution fence and all eight gotchas
reproduce exactly; execution is clean and offline-safe at 7.8 s; the promoted `generate` module matches
`INTERFACES.md`, passes ruff and 37 pytest cases, and agrees with the inline implementation token-for-token;
`FAST_DEMO=False` is runnable end-to-end; ownership and scratch hygiene are intact. The five items in §6 are
advisories only, none blocking. **Transitioning `m07_04_decoding` to `ready_to_integrate`.**
