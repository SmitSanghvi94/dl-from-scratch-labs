# QA Review — `m05_03_attention_alignment` (M5.3 Attention and Alignment)

- **Task:** `m05_03_attention_alignment` · module **M5** · book `dl` · **PDF pages 356–371** (printed **326–341**)
- **Notebook:** [`05_sequences/m05_03_attention_alignment.ipynb`](../../05_sequences/m05_03_attention_alignment.ipynb) — **72 cells (47 Markdown / 25 code)**, kernel `llm-reasoning-lab`
- **Task flags:** `promoted_module: null`, `test_file: null`, `requires_fast_demo: false`, `attempts: 2/2` (last-chance QA)
- **QA reviewer:** `qa-wf15-m05_03_attention_alignment` — did not author this notebook. Freshness: `author_history[-1] = author-wf15-m05_03_attention_alignment` ≠ reviewer id. Claimed `2026-12-12T20:15:01Z` (`review → in_review`).
- **This is a re-review.** The previous QA (`qa-wf14-…`, 19:57:01Z) failed **rubric 5** with three cell-indexed Markdown errors. All three were fixed by `author-wf15-…`; this report re-audits every rubric point from scratch rather than trusting the fix note.
- **Scope:** all 10 rubric points; **two full top-to-bottom CPU executions** compared by output hash; independent replay of all 22 non-starter code cells in a fresh process and byte-diff against stored stdout; verbatim replay of all 3 lesson `<details>` solutions and of both wrap-up exercise snippets; all 18 `> **Watch out:**` callouts re-checked (including re-running the claimed exceptions/values); every digit-bearing ```text block cross-checked against stdout; PDF 356–371 re-read for fidelity and originality; ownership / scratch / offline / device / link / duplicate audits.
- **Write scopes used:** refreshed notebook outputs (`nb_tool.py execute`) + this report only. No notebook prose/code edits, no `src/`, `tests/`, `books/`, `PROGRESS.md`, governance, or git operations.
- **Result:** **PASS — 10/10.**

---

## 1. Measured runtime, validation, stats

| Check | Command | Result |
| :--- | :--- | :--- |
| Execution (QA run 1) | `uv run python scripts/nb_tool.py execute 05_sequences/m05_03_attention_alignment.ipynb --device cpu --timeout 60` | `EXECUTED … in 7.3s (device=cpu, timeout/cell=60s)`, exit 0; wall clock incl. `uv` startup **8.65 s** |
| Execution (QA run 2, determinism) | same command | `EXECUTED … in 6.4s`; wall **7.44 s**; cell-output hash `9d3cc4a2…` **identical to run 1** |
| Validation | `uv run python scripts/nb_tool.py validate … --require-executed` | `PASS 05_sequences\m05_03_attention_alignment.ipynb (kernel=llm-reasoning-lab, code=25, cells=72)` |
| Stats | `uv run python scripts/nb_tool.py stats … --json` | JSON below |
| Outputs | `uv run python scripts/nb_tool.py read-outputs … --max-chars 1200` | 22 non-starter code cells all carry stored stdout; **0 tracebacks**; 3 starter cells have no outputs, as the contract allows |
| Independent replay | fresh process, all 22 non-starter code cells `exec`'d in order, stdout diffed against stored outputs | **0 mismatches, 0 tracebacks** |
| Solutions | 3 `<details>` snippets executed verbatim (cells 19, 52, 70) | **3/3 exact match** with their "Expected output" blocks |
| Wrap-up exercises | both code snippets inside cell 71 executed and their numeric claims re-measured | matches (§4) |
| Output-block cross-check | every digit-bearing line of every ```text block in Markdown vs stdout/solution replay | **all output blocks verbatim** (digits in cells 2, 6, 9, 20, 53, 56 are aligned ASCII diagrams; 9 re-derived) |

```json
{
  "total_cells": 72,
  "markdown_cells": 47,
  "code_cells": 25,
  "markdown_words": 11209,
  "avg_words_nontrivial_markdown": 238.5,
  "details_blocks": 4,
  "starter_code_cells": 3,
  "executed_code_cells": 25,
  "tracebacks": 0,
  "has_fast_demo": false,
  "stub_markers": [],
  "path": "05_sequences\\m05_03_attention_alignment.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

Budget: **6.4–7.3 s ≪ 60 s**; the two runs are byte-identical, so the notebook is deterministic. `requires_fast_demo` is `false` and `stats.has_fast_demo` is `false`, consistent with the manifest: the notebook's only path is already the tiny offline path, so no `FAST_DEMO`/`else:` pair is owed. Device is forced with `LLM_LAB_DEVICE=cpu`; setup cell 1 prints `torch: 2.15.0+cpu` / `device: cpu` exactly as `STYLE_GUIDE.md` §3 requires.

### Depth floors (`STYLE_GUIDE.md` §5), measured per lesson

| Lesson | cells | Markdown words | non-starter code cells | `Watch out` | `<details>` | starter | ASCII diagrams |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | ---: |
| 5.9 Attention as a soft lookup (cell 2) | 2–19 | 2850 | 5 (4, 7, 10, 13, 15) | 5 (5, 8, 11, 14, 16) | 1 (19) | cell 18 | 3 (2, 6, 9) |
| 5.10 Alignment scores and context vectors (cell 20) | 20–52 | 4342 | 11 (22, 25, 28, 30, 32, 35, 37, 40, 43, 45, 48) | 8 (23, 26, 31, 33, 38, 41, 46, 49) | 1 (52) | cell 51 | 1 (20) |
| 5.11 Attention for machine translation (cell 53) | 53–70 | 2527 | 5 (54, 57, 60, 63, 66) | 5 (55, 58, 61, 64, 67) | 1 (70) | cell 69 | 2 (53, 56) |
| Wrap-up | 71 | 622 | 0 | 0 | 1 (book exercises) | – | 0 |

Totals: **11 209 Markdown words** (floor 1200 for 3 lessons), **6 ASCII diagrams** (floor 3, ≥1 per lesson), **18 `Watch out` callouts**, **4 `<details>`** (3 lesson solutions + wrap-up exercises), **exactly 3 starter cells**, **0 stub markers**, **0 duplicate / near-duplicate Markdown cells**, **0 unexecuted non-starter code cells**. Longest code cell: **cell 57 = 28 non-blank lines** (< 40 hard ceiling; above the 25-line typical target — advisory 3). All three required lesson headings are present verbatim at cells **2, 20, 53**.

---

## 2. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed`: `PASS (kernel=llm-reasoning-lab, code=25, cells=72)`; `stats`/`read-outputs` parse cleanly; 25 code cells, 0 tracebacks; the 3 starter cells (18, 51, 69) are pure comment stubs with no outputs. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | **7.3 s** (wall 8.65 s) and **6.4 s** (wall 7.44 s), exit 0, `tracebacks: 0`; cell 1 prints `torch: 2.15.0+cpu`, `device: cpu`; identical output hash across both runs; fresh-process replay reproduces all 22 stdout streams byte-for-byte. |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stubs, no >40-line wall | **PASS** | Lessons at cells 2/20/53 = the three manifest titles verbatim. 2850/4342/2527 words; 5/11/5 non-starter code cycles; tail lesson 5.11 is not compressed (5 cycles, 5 callouts, decoder + alignment + heatmap). `stub_markers: []`; longest code cell 28 non-blank lines (cell 57) — under the 40-line ceiling. |
| 4 | `owned_gap_apis` toy micro-lesson before first production use; `referenced_gap_apis` reminder + working link | **PASS** | `.softmax`: Markdown 3 → toy code **4** `(3,4)` incl. the measured `dim=0` and missing-`dim` failures → walkthrough 5, before first production use in 7. **attention alignment**: Markdown 21 → toy code **22** `(3,4)` scores/weights/argmax → walkthrough 23, before the `(8,9)` table in 35. **context vector**: Markdown 24 → toy code **25** (one-hot/uniform/blend) → walkthrough 26, before production mixing in 35/54. Referenced `torch.softmax` (cells 0, 3) and `nn.Linear` (cell 42) each carry a one-sentence reminder plus a relative link that resolves on disk; `nn.Linear` is first used in 43, i.e. after the reminder. |
| 5 | Walkthroughs accurate; claims about executed behaviour/output match stdout; concrete reproducing gotchas | **PASS** | 18/18 gotchas reproduce (§5). Every ```text output block matches stored stdout, and every solution/exercise block reproduces exactly (§4). The three prior-QA failures are fixed and re-verified: **cell 5** no longer promises a `softmax(dim=0)` demo in 5.10 — the failure is now executed in **cell 4** (`dim=0 row sums: [0.9891, 0.2419, 2.769]`, `dim=0 rows all one: False`) and quoted in cell 5; **cell 8** now says the raw dot product `1.0` divided by `sqrt(4)=2.0` is the printed score **`0.5`** (stdout `scores row 0: [0.5, 0.0, 0.0, 0.25, 0.0]`); **cell 23** now says `1.8` is **`1.4`** above `0.4` (re-derived from the cell's own scores). No remaining claim contradicts stdout; illustrative hypotheticals (`-7.2`, `500`) are not asserted as outputs (advisory 5). |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter + collapsible `<details>` solution | **PASS** | 5.9: 17 (takeaway + "Try it yourself") / 18 starter / 19 solution; 5.10: 50 / 51 / 52; 5.11: 68 / 69 / 70. 3 takeaways, 3 "Try it yourself", 3 starter stubs, 4 `<details>` (3 lesson solutions + wrap-up book exercises). |
| 7 | Fresh original prose, ASCII diagrams on flow changes, balanced renderable LaTeX | **PASS** | 6 aligned ASCII diagrams at shape/flow changes (2, 6, 9, 20, 53, 56). 36 `$` characters, `$$` count 2 (one display block in cell 6); per-cell parity even; only `\cdot`, `\exp`, `\frac`, `\qquad`, `\sqrt`, `\sum` macros (no `\text`/`\begin`/`\end`). n-gram comparison vs PDF 356–371: **0 shared 12-word prose runs**; the only ≥8-word overlaps are the chapter's quoted example sentences and its own class/argument names (`num_in_features`, `num_out_features`, `Wq/Wk/Wv`, `Q @ K.transpose…`). Cross-notebook check: only 5 shared 10-grams with the other 27 notebooks, all template headings ("New PyTorch features unlocked here …", "`<details>`/Book exercises" boilerplate) and one cross-reference link label. |
| 8 | Artifact I/O via `get_artifacts_dir()`, device via `get_device()`, `FAST_DEMO` when required | **PASS** | `requires_fast_demo: false` → no `FAST_DEMO` obligation (`stats.has_fast_demo: false`; manifest-consistent). Cell 1: `set_seed(123)`, `DEVICE = get_device()`, prints `torch:`/`device:`. Only artifact I/O is `get_artifacts_dir("fixtures/m05_03_glove")` (cell 30); fixture regenerated deterministically (seeded `torch.Generator`), 109 786 B, 43 lines × 301 fields, same GloVe `.txt` format re-read by the same loader (cell 32). No `urllib`/`requests`/`hf_hub`/`socket`/`download`, no absolute paths, no `sys.path`, no `os.chdir`, no `.cuda()`; every random tensor is seeded (`Generator`/`manual_seed` in 13, 15, 30, 43, 48, 57, 71); tensors/models moved with `.to(DEVICE)`; all imports live in cell 1. |
| 9 | Strict file ownership; promoted module/test (if any) match `INTERFACES.md`, ruff + pytest, inline match | **PASS** | `promoted_module`/`test_file` = `null` → no module/test obligations, so no ruff/pytest and no wrap-up library check are owed. `INTERFACES.md` lists 24 modules and states "M1-M5 … promote nothing"; no M5 entry exists. `src/`/`tests/` contain no reference to this task; the inline classes (43/48/57) are lesson code only, not promoted. Notebook is the only file the author wrote in this task; QA wrote only refreshed outputs + this report. |
| 10 | `./books/` and governance untouched; `artifacts/tmp/<task>/` cleaned | **PASS** | `books/` newest mtime 12-12 13:13 (pre-wave, 38.8 MB `dl` untouched); `AGENTS.md` 13:22, `CURRICULUM.md` 13:21, `pyproject.toml`/`uv.lock` 13:22, `.gitignore` 11-12 19:47, `.agents/roles/*` 11-12 19:32, `STYLE_GUIDE.md` 12-12 23:43, `INTERFACES.md` 22:17 — all predate the author's first claim (19:03:11Z). `PROGRESS.md` (19:58:35Z) falls in the gap between the wave-14 author's transition (19:38:54Z) and the wave-15 claim (20:00:15Z), i.e. an Integrator/Orchestrator render, not an author write; no governance file matches either author window. `src/from_scratch_lib/book1/__init__.py` 16:43Z, `book2/__init__.py` 12:00Z, `common.py`/`tests/test_common.py` 11-12 — untouched. `artifacts/tmp/m05_03_attention_alignment/` does **not** exist; the only task artefact is the 109 786 B fixture under `artifacts/fixtures/m05_03_glove/`. |

---

## 3. Prior-QA blocking fixes — re-verified

| Prior item | Claim then | Current state (measured) |
| :--- | :--- | :--- |
| 1. Cell 5 | promised a `softmax(dim=0)` "broken row sums" demo in 5.10 that did not exist | **FIXED.** Cell 4 now computes `wrong_axis = logits.softmax(dim=0)` and prints `dim=0 row sums: [0.9891, 0.2419, 2.769]`, `dim=0 col sums: [1.0, 1.0, 1.0, 1.0]`, `dim=0 rows all one: False`; cell 5 quotes all three and no longer references a demo in 5.10. Replayed: exact match. |
| 2. Cell 8 | said score entry `[0, 0]` "is `1.0`" vs stdout `0.5` | **FIXED.** Cell 8 now reads "the dot product … is `1.0`, and the division by `sqrt(4) = 2.0` turns that raw `1.0` into the printed score `0.5`". Measured: `Q[0] @ K[0] = 1.0`; `/2 = 0.5`; stdout `[0.5, 0.0, 0.0, 0.25, 0.0]`. |
| 3. Cell 23 | said `1.8` is "`0.5` above" `0.4` (actual gap 1.4) | **FIXED.** Cell 23 now says "`1.4` above its second-best score of `0.4`"; row-1 scores are `[0.1, 1.8, 0.4, 0.2]` → gap 1.4; weights `[0.112, 0.6131, 0.1512, 0.1238]` unchanged. |

Four prior advisories were also cleaned up: cell 27 no longer pairs "`teacher` and `teacher`" (now `she`/`her`, `improved`/`improve`, `The`/`the`); cell 34 no longer claims a "same function" defined earlier (now "repeat the … recipe from 5.9, packed into one reusable function"); cell 23 dropped the loose "three quarters of a row" generalization; no filler intensifiers ("obviously"/"clearly") remain.

---

## 4. Cross-checked numbers (≥8) — quoted vs executed

Every value below was matched against `read-outputs` stdout and against the independent replay; both were identical.

| Cell (walkthrough) | Quote | Executed value | Match |
| ---: | :--- | :--- | :--- |
| 5 | `weights row 0: [0.6095, 0.2242, 0.136, 0.0303]`; `row sums: [1.0, 1.0, 1.0]`; `range: [0.0303, 0.6439]`; `dim=0 row sums: [0.9891, 0.2419, 2.769]`; `dim=0 col sums: [1.0, 1.0, 1.0, 1.0]`; `no dim -> TypeError: softmax() missing 1 required positional arguments: "dim"` | same | ✔ |
| 8 | `scores row 0: [0.5, 0.0, 0.0, 0.25, 0.0]`; `weights row 0: [0.2779, 0.1686, 0.1686, 0.2164, 0.1686]`; `attention output row 0: [4.4396, 3.5626]` | same; `[0,0]` raw dot `1.0` → printed `0.5`; hand sum `2.779+0.843+0.649+0.1686=4.4396` re-derived | ✔ |
| 9 (diagram) | `scores row 2: [0.25, 0.25, 0.0, 0.25, 0.0]` → soft weights `[0.22, 0.22, 0.17, 0.22, 0.17]` | computed row-2 weights `[0.2194, 0.2194, 0.1709, 0.2194, 0.1709]` | ✔ |
| 11 | `argmax key index per query: [0, 1, 0]`; `hard row 2: [10.0, 0.0]`; `soft row 2: [3.8777, 4.0971]` | same | ✔ |
| 14 | `d=300 \| raw max 44.6387 \| scaled max 2.5772 \| top weight raw 1.0000 \| scaled 0.8053`; `slope … raw 0.00e+00 \| scaled 1.57e-01`; `44.6387 / 17.3205 = 2.5772` | same; `sqrt(300)=17.3205`, `44.6387/17.3205=2.5772` re-derived | ✔ |
| 16 | `Q @ K without transpose -> RuntimeError: mm: mat1 and mat2 shapes cannot be multiplied (3x4 and 5x4)`; `4x4 @ 4x4 without transpose runs: (4, 4)`; `differs from the transposed product: True` | same | ✔ |
| 19 (solution) | `scores: [0.5, 0.5, 0.0, 0.5, 0.0]`; `weights: [0.2374, 0.2374, 0.144, 0.2374, 0.144]`; `output: [3.9494, 4.1868]`; `row sum: 1.0` | reproduced exactly (fresh process) | ✔ |
| 23 | `best key per query: [0, 1, 3]`; `weights row 1: [0.112, 0.6131, 0.1512, 0.1238]`; `peak weight per query: [0.703, 0.6131, 0.7499]`; "between `0.2501` and `0.3869` … flows to the other three keys" | same; gap `1.8-0.4=1.4`; `1-peaks=[0.297, 0.3869, 0.2501]` | ✔ |
| 26 | `one-hot context: [1.0, 0.0]`; `uniform equals mean: True`; `blend context: [0.8, 0.5]`; `weights sum: 1.0 1.0 1.0` | same; `0.6·1+0.1·2=0.8`, `0.3+0.2=0.5` re-derived | ✔ |
| 29 | `concept axes: 26`; `words on one axis: 39`; four mixed words | same | ✔ |
| 31 | `fixture: glove.tiny.300d.txt \| words: 43 \| dim: 300`; `bytes: 109786`; `first 58 chars: 'The 8.08434 -0.04444 -0.07588 -0.14700 0.08715 0.16509 -0.'` | same; file on disk = 43 lines, 301 fields, **109 786 B**; `8.08434 = concept_scale·1.0 + noise` | ✔ |
| 33 | `loaded words: 43`; `query tokens: 8 \| key tokens: 9`; `(8, 300)` / `(9, 300)` | same | ✔ |
| 36 | `attention matrix: shape=(8, 9)`; `row sums all one: True`; `weights range: [0.0080, 0.9254]` | same; uniform row would be `1/9 ≈ 0.111` | ✔ |
| 38 | `teacher -> teacher: 0.925`; `student -> student: 0.920`; `she -> her: 0.870`; `improved -> improve: 0.786`; `The -> the: 0.458`; `praised row max-min: 0.0387`; `because row max-min: 0.0372`; `distance to 'her': 12.4591`; `max key-row norm: 9.5627`; `max context-row norm: 8.3617` | same | ✔ |
| 44 | `parameters: 28896`; `same argmax alignment: 2 of 8 query tokens`; `3·(300·32+32)=28896` | same; `300·32+32=9632` re-derived | ✔ |
| 46 | `loss: 0.0079`; `Wq grad norm: 0.0042`; `every projection has a grad: True` | same | ✔ |
| 49 | `broadcast pair tensor: (8, 9, 32)`; `max \|additive - dot-product weights\|: 0.8329`; `additive top-1 == dot-product top-1: 0 of 8` | same; swapped `unsqueeze` pair broadcasts to `(9, 8, 32)` as the callout claims | ✔ |
| 52 (solution) | `weights identical after flipping values: True`; `outputs identical … False`; `[7.5223, 0.1318, 0.2016]` → `[0.6119, -0.088, -0.1273]` | reproduced exactly | ✔ |
| 55 | `distinct context rows: 1` (single summary) vs `distinct context rows: 8`; `closest two step contexts: 4.6748`; `widest two step contexts: 12.0961` | same | ✔ |
| 58 | `parameters: 272405`; `concatenation needs a wider head -> addmm: mat1 and mat2 shapes cannot be multiplied (8x600 and 300x5)`; `3·(300·300+300)=270900` + `300·5+5=1505` | same; arithmetic re-derived | ✔ |
| 61 | `El: The 0.365 \| book 0.439 \| peak 0.439`; `compré: I 0.523 \| bought 0.246 \| peak 0.523`; `weights range: [0.0058, 0.9430]`; `source words with weight >= 0.1 … [2, 1, 1, 2, 1, 1, 1, 1]`; "six of eight rows single-minded" (`0.836/0.830/0.857/0.812/0.884/0.943`) | same | ✔ |
| 64 | `hard index: 3 -> I`; `hard context norm: 9.119`; `soft context norm: 5.3124`; `distance hard vs soft: 5.0108`; `weight on top-2 source words: 0.7692`; leftover `0.2308` | same; `0.523+0.2462=0.7692`, `1−0.7692=0.2308` re-derived | ✔ |
| 70 (solution) | `Crees -> [('you', 0.542), ('think', 0.262)]`; `deberíamos -> [('we', 0.516), ('should', 0.269)]`; `rows sum to one: True` | reproduced exactly | ✔ |
| 71 (wrap-up) | `44.6387` / `1.0000` / `0.8053`; `teacher -> teacher 0.925`; `0.0387`; `2 of 8`; `distinct context rows: 1` vs `8`; `El` `0.365`/`0.439`; `compré` `0.523`/`0.2462` | same | ✔ |
| 71 ex.1 | diagonal weights `0.699–0.961`; `A` row gives `0.248` to `the`; all nine rows argmax to themselves | re-measured: `0.6993`–`0.9607`, `A→the 0.2478`, **9/9** | ✔ |
| 71 ex.2 | key-only projection `90300` parameters; keeps plain argmax `1 of 8` | re-measured exactly (`300·300+300 = 90300`) | ✔ |

**Gotcha ledger — all 18 `Watch out:` callouts re-checked:** cell 5 (`softmax` without `dim` raises the quoted `TypeError`, demonstrated in cell 4), 8 (zero-score keys keep `0.1686` while the runner-up has `0.2164`), 11 (`argmax` hides a three-way tie; printed `[10.0, 0.0]` vs soft `[3.8777, 4.0971]`), 14 (`d=300` raw top weight `1.0000`, slope `0.00e+00` — p is exactly 1.0 in float32), 16 (missing transpose is a shape error when lengths differ — `(3x4 and 5x4)` — and silent when square), 23 (argmax of row 1 discards `0.3869`), 26 (convex combination needs weights summing to one; the cell prints all three sums), 31 (fixture is rewritten every run; quoted table is the spec), 33 (surface-form keyed dict), 38 (`praised -> improve 0.133` on a `0.0387` spread), 41 (global colour scale hides flat rows; cell 40 uses `vmin=0, vmax=max`), 46 (initialised trainable attention agrees on only `2 of 8`), 49 (swapped `unsqueeze` broadcasts — printed `(8, 9, 32)`, swapped reproduces `(9, 8, 32)`), 55 (single-key softmax is a silent no-op; `distinct context rows: 1`), 58 (concatenation rejects a `600`-wide row: `(8x600 and 300x5)`), 61 (`El` vs `libro` asymmetry), 64 (soft-norm shrink is geometry; `0.2308` leftover mass), 67 (non-square heatmap can transpose silently). **All reproduce; none asserts a result that contradicts stdout.**

---

## 5. PDF fidelity spot-check (pages 356–371)

| Notebook claim | PDF evidence | Verdict |
| :--- | :--- | :--- |
| Cells 2/7: attention as a soft lookup; dot-product score, `sqrt(d)` scaling, softmax, weighted sum of values | pp.358–360 (dot-product similarity, "divide … by the square root of the embedding dimension", softmax, attention output) | faithful |
| Cells 2/9/11: dictionary / hard-lookup analogy, soft lookup returns a blend | p.360 NOTE ("analogous to a hash table lookup … queries … keys … values") | faithful (own wording) |
| Cells 20–38: query sentence "The teacher praised a student because she improved" over key "A student asked the teacher to help her improve"; exact matches and `she`→`her` | p.356 (both sentences), pp.357–358 (token lists), p.362 (`teacher`/`student` align; `she`→`her`) | faithful |
| Cells 27–33/39–41: GloVe-format 300-d embeddings + attention heatmap with tokens on both axes | pp.358, 361–362 (GloVe 42B.300d, `plot_attention`, Figure 8-3) | faithful (offline fixture disclosed in cell 27) |
| Cells 42–46: trainable dot-product attention with `Wq/Wk/Wv`, same score recipe | pp.363–364 (Listing 8-4, `num_in_features`/`num_out_features`) | faithful |
| Cells 47–49: additive attention — project Q/K, add, `tanh`, `Ws` to one score, softmax | pp.365–366 (Listing 8-5) | faithful |
| Cells 53–58: encoder→decoder bottleneck; decoder hidden state as queries, encoder states as keys/values; context **summed** with decoder outputs, then dense head; concatenation is the expressive alternative needing wider later layers | pp.366–368 (Listing 8-6 `decoder_outputs = decoder_outputs + attn_contexts`, p.368 concat trade-off) | faithful |
| Cells 54–67: translation "The book that I bought is very interesting ." → "El libro que compré es muy interesante ."; soft alignment `El`→`The`+`book`, `compré`→`I`+`bought` | pp.370–371 (predicted translation, Figure 8-5, soft-alignment paragraph) | faithful |
| Cells 68/70: interrogative follow-up "Do you think that we should go home ?" → "¿ Crees que deberíamos ir a casa ?" | p.371 | faithful |
| Cell 71 exercises: self-attention matrix (8-1) and key-only "general attention" variant (8-4) | pp.362–363, p.365 | faithful (adapted, disclosed as "adapted", own sentence/implementation — advisory 8) |

Originality: 12-gram comparison of notebook Markdown+code against PDF 356–371 yields **no shared 12-word prose run**; 10-gram hits are confined to the two quoted example sentences (data the notebook must quote), the chapter's class/argument names (`num_in_features`, `num_out_features`, `Wq/Wk/Wv`) and the canonical `Q @ K.transpose(-2,-1) / sqrt(d)` expression. Within the repository, only 5 ten-word template phrases are shared with other notebooks. Prose and diagrams are freshly written.

---

## 6. Artifacts, ownership, offline, links

- **Artifact I/O:** only `get_artifacts_dir("fixtures/m05_03_glove")` (cell 30); the fixture keeps the real GloVe `.txt` format (one word + 300 five-decimal values per line), is written with `encoding="utf-8"` and re-read by the same loader (cell 32). Measured 109 786 B, 43 words, `assert len(values) == embed_dim` per line. No absolute paths, no `sys.path`, no `os.chdir`.
- **Offline behaviour:** no network imports or calls anywhere (`urllib`/`requests`/`http`/`hf_hub`/`download`/`socket` absent); the 6.4–7.3 s runs needed no network. `requires_fast_demo: false`, so no `FAST_DEMO` branch is owed; the single executed path is already the offline tiny path, and cell 27 documents the one substitution (`glove.42B.300d.txt`) plus how to restore the full-book asset.
- **Device seeding:** `set_seed(123)`, `DEVICE = get_device()`, both printed (cell 1); deterministic generators (`manual_seed`) for the fixture (cell 30) and demos (13, 15, 43, 48, 57); tensors/models use `.to(DEVICE)`; no `.cuda()`; every import sits in the setup cell.
- **Ownership / scratch:** author wrote only the task notebook; QA wrote only refreshed outputs + this report. `artifacts/tmp/m05_03_attention_alignment/` does not exist. `books/` untouched (newest mtime 12-12 13:13); every governance mtime predates the author's claim window; no `src/`/`tests/` write falls in either author window. No git operations were run.
- **Links / duplicates:** 0 duplicate or near-duplicate Markdown cells. **8/9 relative links resolve**; the single miss is the forward link to `../06_transformers/m06_01_self_attention.ipynb` (advisory 1). Repo-wide: 241 relative links across 28 notebooks, 3 unresolved, all forward pointers to queued tasks (this one, `m07_03`, `m09_04`) — the established "next notebook" convention.

---

## 7. Verdict

**VERDICT: PASS — 10/10 rubric points.**

Rubrics 1–10 all pass on measured evidence: the notebook validates and executes twice on CPU in **6.4–7.3 s** with zero tracebacks and byte-identical outputs; all 22 non-starter code cells replay exactly in a fresh process; all 3 lesson solutions and both wrap-up exercise snippets reproduce verbatim, including every derived claim (`0.699–0.961`, `0.248`, `90300`, `1 of 8`); all 18 gotchas reproduce; depth is strong (11 209 words, 18 callouts, 6 diagrams, 3 practice reps, 20+ full instructional cycles); prose is original and faithful to PDF 356–371; artifacts, offline behaviour, device seeding and ownership are clean. The three rubric-5 defects that blocked the previous attempt are fixed and re-verified, as are four of the previous advisories. This task is ready for integration.

### Advisories (non-blocking; recorded for the record, not grounds for FAIL)

1. **Cell 71 (forward link).** `../06_transformers/m06_01_self_attention.ipynb` does not resolve yet (`06_transformers/` is not authored; task status `queued`). The path matches the `m06_01_self_attention` manifest exactly and follows the repo-wide "next notebook" convention (3 unresolved forward links out of 241 today).
2. **Cell 4 (micro-lesson length).** The `.softmax` toy cell is 18 non-blank lines versus the `STYLE_GUIDE.md` §7 "2–8 lines" guidance; it stays on toy data and carries the measured `dim=0` and missing-`dim` demonstrations, so the micro-lesson requirement itself is met.
3. **Cell 57.** 28 non-blank lines (33 total) — above the 25-line typical target, under the 40-line hard ceiling; the class body plus call is coherent and cell 58 walks the shapes and the concatenation failure but not every line.
4. **Cell 9 (ASCII diagram).** `[0.22, 0.22, 0.17, 0.22, 0.17]` is a rounded 2-dp restatement printed by no cell; re-derived exactly (`0.2194`, `0.2194`, `0.1709`, …). Diagram, not a stdout claim.
5. **Cell 3 (illustrative values).** "a dot product can come out as `-7.2` or `44.6`" — hypothetical phrasing; `44.6` echoes the measured `44.6387`. Not asserted as an output.
6. **Cell 14 (wording).** "the scaled column does not climb" while the scaled max goes `1.9061 → 2.6205 → 2.5772`; the intended contrast (raw `5.39 → 44.64`, top weight saturating at `1.0000`) is correct and every quoted number is from stdout.
7. **Sub-part lead-ins.** Cells 34 (114 words), 39 (63), 62 (75), 65 (51) are short pre-code bridges inside lessons of 2850/4342/2527 words; acceptable pacing, below the 120-word "major concept" guide.
8. **Cell 71 exercises.** Both are labelled "adapted"; exercise 1 reuses the key sentence rather than PDF exercise 8-1's "Gardens and zoos …" sentence, and exercise 2 implements exactly exercise 8-4's key-only general attention. Adaptation is disclosed and freshly worded.
9. **Cell 67 gotcha.** The "non-square heatmap can silently transpose" caution is generic and not exercised by the cell; it is a true statement, not a claimed result.
10. **`PROGRESS.md` mtime** (19:58:35Z) falls between the wave-14 author's transition (19:38:54Z) and the wave-15 claim (20:00:15Z), i.e. an Integrator/Orchestrator render — not an author write; recorded so the timestamp is not misread as an ownership violation.

---

## 8. Transition

- `review → in_review` claim by `qa-wf15-m05_03_attention_alignment` at `2026-12-12T20:15:01Z`.
- `in_review → ready_to_integrate` with `--review-report tasks/reviews/m05_03_attention_alignment.md --verified-cmd "qa execute+validate+rubric" --duration 479`.
- Notebook execution measured during QA: **7.3 s** (wall 8.65 s) and **6.4 s** (wall 7.44 s) incl. `uv` startup; output hash identical (`9d3cc4a2…`).

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 05_sequences\m05_03_attention_alignment.ipynb (kernel=llm-reasoning-lab, code=25, cells=72)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 25/25 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 9/9 relative links resolve |
| Rewritten link labels | **PASS** — `02_tensors` -> **1.0 Tensors, computation graphs, and gradients**; the API-label `torch.matmul` link now points to M1.1 §1.0 (heading verified verbatim) |
| Referenced gap APIs | **PASS** — `nn.Linear` (owner `m01_01_neuron_classification`) has a reminder + resolving owner link; no non-M0 referenced API |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

