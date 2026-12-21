# QA Review — `m06_01_self_attention` (M6.1 Self-Attention and Multi-Head Attention)

- **Task:** `m06_01_self_attention` · module **M6** · book `b1` · **PDF pages 72–113** (printed **50–91**)
- **Notebook:** [`06_transformers/m06_01_self_attention.ipynb`](../../06_transformers/m06_01_self_attention.ipynb) — **62 cells (35 Markdown / 27 code)**, kernel `llm-reasoning-lab`
- **Task flags:** `promoted_module: src/from_scratch_lib/book1/attention.py`, `test_file: tests/book1/test_attention.py`, `requires_fast_demo: false`, `attempts: 2/2`
- **QA reviewer:** `qa-wf17-m06_01_self_attention` — did not author this notebook. Freshness: `author_history[-1] = author-wf17-m06_01_self_attention` ≠ reviewer id. Claimed `2026-12-12T21:14:56Z` (`review → in_review`).
- **Round 2 scope:** re-audit after the round-1 FAIL. Re-ran one full top-to-bottom CPU execution, validated, `stats`, `read-outputs`, an independent fresh-process replay of all 23 non-starter code cells diffed against stored stdout, verbatim replay of all 5 `<details>` snippets, all 21 `> **Watch out:**` callouts, 20+ quoted numbers, PDF 72–113 fidelity + originality n-grams, `INTERFACES.md`, ruff/pytest, wrap-up module-vs-inline check, and ownership / scratch / offline / device / link audits.
- **Write scopes used:** refreshed notebook outputs (`nb_tool.py execute`) + this report only. No notebook prose/code edits, no `src/`, `tests/`, `books/`, `PROGRESS.md`, governance, or git operations.
- **Result:** **PASS — 10/10.** Both round-1 blocking defects (cells 20 and 46) are fixed and now reproduce in-cell; all nine round-1 advisories were resolved or remain non-blocking.

---

## 1. Measured runtime, validation, stats

| Check | Command | Result |
| :--- | :--- | :--- |
| Execution | `uv run python scripts/nb_tool.py execute 06_transformers/m06_01_self_attention.ipynb --device cpu --timeout 60` | `EXECUTED … in 6.4s (device=cpu, timeout/cell=60s)`, exit 0; wall clock incl. `uv` startup **7.63 s** |
| Validation | `uv run python scripts/nb_tool.py validate … --require-executed` | `PASS 06_transformers\m06_01_self_attention.ipynb (kernel=llm-reasoning-lab, code=27, cells=62)` |
| Stats | `uv run python scripts/nb_tool.py stats … --json` | JSON below |
| Outputs | `uv run python scripts/nb_tool.py read-outputs …` | 23 non-starter code cells carry stored stdout; **0 tracebacks**; 4 starter cells (8, 22, 38, 58) are comment stubs with no outputs, as the contract allows |
| Independent replay | fresh process, all 23 non-starter code cells `exec`'d in order, stdout diffed against stored outputs | **0 mismatches, 0 tracebacks** → deterministic and reproducible |
| Solutions | 5 `<details>` snippets replayed verbatim in that same process | **5/5 byte-exact** against the Markdown blocks |
| Promoted module | `uv run ruff check src/from_scratch_lib/book1/attention.py tests/book1/test_attention.py` | `All checks passed!` (exit 0) |
| Formatting | `uv run ruff format --check …` | `2 files already formatted` |
| Promoted tests | `uv run pytest tests/book1/test_attention.py -q` | **32 passed** (`--co -q` → 32 collected) |
| Output-block cross-check | every digit-bearing fenced ` ```text ` block vs stored stdout / replay | all executed-output blocks verbatim |

```json
{
  "total_cells": 62,
  "markdown_cells": 35,
  "code_cells": 27,
  "markdown_words": 9544,
  "avg_words_nontrivial_markdown": 272.7,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 27,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "06_transformers\\m06_01_self_attention.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

Budget: **6.4 s ≪ 60 s**. `requires_fast_demo: false`; the notebook still ships a `FAST_DEMO`/`else:` pair (both branches valid dict literals) but owes none. Device is forced through `LLM_LAB_DEVICE=cpu`; setup cell 1 prints `torch: 2.15.0+cpu` / `device: cpu` exactly as `STYLE_GUIDE.md` §3 requires.

### Depth floors (`STYLE_GUIDE.md` §5), measured per lesson

| Lesson | cells | Markdown words | non-starter code cells | `Watch out` | `<details>` | starter | ASCII diagram |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- |
| 6.1 Why attention replaced recurrence (cell 2) | 2–9 | 1334 | 2 (3, 5) | 2 (4, 6) | 1 (9) | cell 8 | cell 2 |
| 6.2 Queries, keys, values, and scaled dot products (cell 10) | 10–23 | 2046 | 5 (11, 13, 15, 17, 19) | 5 (12, 14, 16, 18, 20) | 1 (23) | cell 22 | cell 10 |
| 6.3 Causal masking: hiding the future (cell 24) | 24–39 | 2367 | 6 (25, 27, 29, 31, 33, 35) | 6 (26, 28, 30, 32, 34, 36) | 1 (39) | cell 38 | cell 24 |
| 6.4 Multi-head attention (cell 40) | 40–60 | 2974 | 9 (41, 43, 45, 47, 49, 51, 53, 55, 60) | 8 (42, 44, 46, 48, 50, 52, 54, 56) | 1 (59) | cell 58 | cell 40 |
| Wrap-up (cell 61) | 61 | 457 | – | 0 | 1 (book exercises) | – | 0 |

Totals: **9544 Markdown words** (floor 2000 for 4 lessons), **4 ASCII diagrams** (floor 3, ≥1 per lesson), **21 `Watch out` callouts**, **5 `<details>`** (4 lesson solutions + wrap-up exercises), **exactly 4 starter cells**, **0 stub markers**, **0 duplicate Markdown cells**, balanced `$` and `\begin`/`\end` in every Markdown cell. All four required lesson headings are present verbatim at cells **2, 10, 24, 40** (matching the manifest titles exactly). Longest code cell: **cell 45 = 32 non-blank / 37 total lines**; **cell 47 = 32 non-blank / 34 total lines** (under the 40-line hard ceiling both ways).

---

## 2. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed`: `PASS (kernel=llm-reasoning-lab, code=27, cells=62)`; `nbformat 4.5`; 62 cells parse; 4 starter cells (8, 22, 38, 58) are pure comment stubs. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | **6.4 s** (wall 7.63 s), exit 0, `tracebacks: 0`; cell 1 prints `torch: 2.15.0+cpu` / `device: cpu`; fresh-process replay of all 23 non-starter code cells reproduces every stored stdout **byte-for-byte** (0 mismatches). The only `try/except` paths (cells 29, 43, 53) are intentional demonstrations printing the real messages as streams. |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stubs, no >40-line wall | **PASS** | Lesson headings at cells 2 / 10 / 24 / 40 = the four manifest titles verbatim. 1334 / 2046 / 2367 / 2974 words; 2 / 5 / 6 / 9 code cycles. The tail lesson 6.4 is the richest (9 cycles: toy transpose → contiguous failure → hand-built pipeline → mask-shape failure → class → instantiated module → per-head reference → failure modes → behaviour suite → promoted check). `stub_markers: []`; longest cell 37 total lines (cell 45), max non-blank 32 — under the 40 ceiling. |
| 4 | `owned_gap_apis` toy micro-lesson before first production use; `referenced_gap_apis` reminder + working link | **PASS** | `scaled dot-product attention`: toy **15** `(3,5)` weights / `(3,1)` context → walkthrough 16, before production 17. `torch.tril`: toy **25** `ones(5,5)` with `diagonal=0/±1` + dtype → walkthrough 26, before use 27/35. `masked_fill`: toy **29** `(4,4)` incl. the float-mask failure → walkthrough 30, before use 35. `register_buffer`: toy **31** dtype/`requires_grad`/`state_dict` → walkthrough 32, before use 35. 4-D attention transpose: toy **41** shapes+strides → walkthrough 42, before 45/47. `.contiguous`: toy **43** view failure + `is_contiguous` → walkthrough 44, before 45/47. Referenced `nn.Linear` and `.softmax` (cell 10 + header cell 0) and `nn.Dropout` (cell 32) each carry a one-sentence reminder plus a relative link; **all 9 referenced/lesson link targets resolve on disk** (only the wrap-up forward pointer misses — advisory 1). |
| 5 | Walkthroughs accurate; claims about executed behaviour/output match stdout; concrete reproducing gotchas | **PASS** | All 23 non-starter code cells are followed by a walkthrough; every digit-bearing quoted output block matches stored stdout / replay. **Both round-1 failures are fixed and now demonstrated by the cell immediately above:** **cell 19** runs a second *forward-and-backward* pass and prints `W_value norm after one pass: 0.314932` → `after a second pass without zero_grad: 0.629863`; cell 20's callout now states exactly that (QA re-ran it: all three norms double — `0.004509→0.009018`, `0.00608→0.012161`, `0.314932→0.629863`). **Cell 45** now pushes both mask shapes through the same `(2,3,8,8)` scores and prints `(H, T, T) mask -> (2, 3, 8, 8)` and `(B, T, T) mask -> The size of tensor a (2) must match the size of tensor b (3) at non-singleton dimension 1`; cell 46 explains the left/right alignment correctly and quotes the error verbatim. All 21 callouts reproduce (§5 ledger). |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter + collapsible `<details>` solution | **PASS** | 6.1: 7 (takeaway + "Try it yourself") / 8 starter / 9 solution; 6.2: 21 / 22 / 23; 6.3: 37 / 38 / 39; 6.4: 57 / 58 / 59. 4 takeaways, 4 "Try it yourself", 4 starter stubs, 5 `<details>` (4 solutions + wrap-up book exercises). All 5 solution blocks replay byte-exactly. |
| 7 | Fresh original prose, ASCII diagrams on flow changes, balanced renderable LaTeX | **PASS** | 4 aligned ASCII diagrams at shape/flow changes (2 recurrence-vs-table, 10 QKV flow, 24 mask table, 40 multi-head pipeline); cell 24's rounded table is explicitly labelled "illustrative … not this page's printed output". `$` parity even and `\begin{cases}`/`\end{cases}` balanced in every Markdown cell. Originality vs PDF 72–113: **0 shared 12-grams, 0 shared 10-grams, 0 shared 8-grams** of prose — every analogy, walkthrough and exercise is freshly worded. |
| 8 | Artifact I/O via `get_artifacts_dir()`, device via `get_device()`, `FAST_DEMO` when required | **PASS** | Cell 1: `set_seed(123)`, `DEVICE = get_device()`, prints `torch:`/`device:`. No artifact I/O at all (no datasets/weights), so no `get_artifacts_dir()` obligation; no absolute paths, no `sys.path`, no `os.chdir`, no `.cuda()`; no network imports or calls (`requests`/`urllib`/`sockets`/`hf_hub`/`from_pretrained` absent). `requires_fast_demo: false` → no obligation; the present `if/else` pair is valid, the `else:` branch is the faithful GPT-2-small shape set (`768/12/1024/8/0.1`). Every random draw that reaches output is seeded (cells 3, 11, 33, 35, 45, 49, 55). |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md`, pass ruff + pytest, inline match | **PASS** | `INTERFACES.md` §`book1/attention.py`: `__init__(d_in, d_out, context_length, num_heads, dropout=0.0, qkv_bias=False)`, `forward(x, mask=None)`, `(B,T,d_in)→(B,T,d_out)`, bool causal buffer `(context_length, context_length)`, `ValueError` when `d_out % num_heads != 0` — module matches exactly (re-verified from source and by constructing it: mask `(8,8) torch.bool`, in `state_dict`, `extra_repr` `d_in=12, d_out=12, context_length=8, num_heads=3, head_dim=4`, divisibility and over-long messages match the notebook's). `ruff check` clean, `ruff format --check` clean, `pytest` **32 passed**. Wrap-up cell 60 imports the promoted class, asserts `parameter names identical: True`, `buffer names identical: True`, loads the inline `state_dict`, and prints `promoted matches inline bit-for-bit: True`. `book1/__init__.py` untouched and does not export the class (Integrator's job). |
| 10 | `./books/` and governance untouched; `artifacts/tmp/<task>/` cleaned | **PASS** | Author window (`21:08:46–21:14:32Z` → local `02:38:46–02:44:32` on 12-13) contains only owned writes: `src/from_scratch_lib/book1/attention.py` `02:39:40`; `tests/book1/test_attention.py` keeps its round-1 mtime `02:03:10`. The notebook's `02:45:05` mtime is the QA `execute` refresh. Other writes in the window belong to concurrent tasks (`m04_03`, `m09_02`), the `PROGRESS.md` render at `02:37:34` (before the claim) and tool caches. `books/` newest mtime `12-12 13:13`; `AGENTS.md`/`CURRICULUM.md`/`pyproject.toml`/`uv.lock` `12-12 13:2x`; `STYLE_GUIDE.md` `23:43`; `INTERFACES.md` `22:17`; `book1/__init__.py` `12-12 22:13`; `PROGRESS.md` `02:37:34` (post-render, not an author write). `artifacts/tmp/m06_01_self_attention/` does **not** exist. |

---

## 3. Blocking fixes

**None.** Both round-1 blocking defects are verified fixed:

1. **Cell 20 / code 19 — gradient accumulation gotcha.** Now a genuine second *forward-and-backward* pass (cell 19 lines 423–426) with the two norms printed, so the claim "adds to these buffers instead of replacing them — that is the doubling the last two lines print" is exactly what the reader sees. Independently re-run: `0.314932 → 0.629863` for `W_value`, and `0.004509 → 0.009018` / `0.00608 → 0.012161` for the other two. No `RuntimeError`, because each pass builds a fresh graph.
2. **Cell 46 / code 45 — mask-shape gotcha.** Cell 45 now *executes* both shapes: `(3, 8, 8)` is accepted and returns `(2, 3, 8, 8)`; `(2, 8, 8)` is rejected with the verbatim `The size of tensor a (2) must match the size of tensor b (3) at non-singleton dimension 1`. Cell 46's explanation ("aligns from the right", "one mask per head, broadcast across both batch items", "adding a batch axis is the failure") is now true for this configuration and quotes the printed message.

---

## 4. Advisories (non-blocking; recorded for the record)

1. **Cell 61 forward link** `m06_02_transformer_block.ipynb` does not resolve yet (`m06_02_transformer_block` is still `queued`). 9 of 10 relative links resolve, including every prerequisite and every `referenced_gap_apis` target; established repo convention accepts forward pointers to queued tasks.
2. **Micro-lesson ordering.** For the five JIT micro-lessons the toy code cell precedes its explanatory Markdown (25→26, 29→30, 31→32, 41→42, 43→44), i.e. Code→MD rather than §7's MD→Code→MD. The paragraph, output walkthrough and "why the next code needs it" are all present, and each API is taught before production use, so the requirement is met — reordering would match the letter of §7.
3. **Cell 48 walkthrough of the class** (240 words) summarizes cell 47's 34-line class (constructor jobs + a prose tour of `forward`) rather than walking every non-trivial line. Within the §3 spirit but lighter than a line-by-line reading.
4. **Cell 45** is 37 total / 32 non-blank lines — above the 25-line target (under the 40 ceiling); walkthrough cell 46 justifies it as the hand-built payoff of lesson 6.4.
5. **`torch.triu`** is first used in cell 29 and is explained in cell 30, but it is not in the header's "New PyTorch features unlocked here" table. It is not in `owned_gap_apis`, so no rubric obligation.
6. **Cell 52's counterfactual** ("reversing the reference's head order would still run but the agreement check would fail") is not exercised by a cell. QA verified it independently: reversed `torch.cat` runs, shape `(2, 8, 12)`, agreement `False`. Moving it into cell 51 would satisfy the "gotcha demonstrated by the cell above" preference.
7. **Cell 20 says "Every gradient is identical"** but the cell prints only `W_value`'s norm before/after. QA verified all three gradients double; printing all three (or saying "the value-projection gradient") would be literal.
8. **Cell 14's "Both rows sum to one"** — only the scaled row's sum is asserted (`rows sum to one: True`); the unscaled softmax row sums to one by construction. Harmless wording.
9. **Cell 34's "default attention dropout in the GPT lessons is … `0.1`"** is course-convention prose, not executed output.
10. **Cell 23's solution block padding** (round-1 advisory 1) is fixed: the block is now byte-exact, including the `f"{word:>6}"` padding.

---

## 5. Cross-checked numbers — quoted vs executed

Every value was matched against `read-outputs`, and the independent replay reproduced each cell's stdout byte-for-byte.

| Cell | Quote | Executed value | Match |
| ---: | :--- | :--- | :--- |
| 2 | `torch: 2.15.0+cpu`, `device: cpu`, config batch 2 / ctx 8 / `d_in` 12 / `d_out` 12 / heads 3 / dropout 0.0; else branch 768/12/1024/8/0.1 | same | ✔ |
| 4 | `the decoder receives: (4,)`; `4 vs 24`; influence `[0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0]`; `all four features agree: True` | same; `0.5**(5-t)` re-derived | ✔ |
| 6 | `weight row 5: [0.1667 ×6]`; `context shape: (6, 4)`; influence `0.3333`; `identical for every token: True`; factor `0.3333/0.03125 = 10.67` | same; ratio re-derived (10.6656) | ✔ |
| 7 | token 0 `0.03125`, token 3 `0.25` | same | ✔ |
| 12 | `embeddings (6,3)`, `queries (6,4)`, `weights per projection: 12`, `bias terms: None`, `3×4=12`, `36` total | same | ✔ |
| 14 | `scores (6,6)`; row 1 `[-0.0364, 0.0173, -0.098, 0.1044, 0.0263, -0.1031]`; scaled max `0.1768`; unscaled `0.1873`; `rows sum to one: True`; `sqrt(768/4) ≈ 13.9` | same; `sqrt(192)=13.856` re-derived | ✔ |
| 16 | toy weights `0.2910/0.1430/0.2910/0.0710/0.2040`; toy context `27.54/29.70/27.97`; rows sum `True` | same | ✔ |
| 18 | `context shape (6,4)`; `row 1 weights` = scaled row; `loop and matmul agree: True`; `context row 1 [0.0813, 0.0102, 0.0794, -0.0266]`; cosine `0.3031` | same | ✔ |
| 20 | grad norms `0.004509`, `0.00608`, `0.314932`; `every gradient finite: True`; `0.314932` → `0.629863` after the second pass | same (independent rerun, all three doubled) | ✔ |
| 26 | `tril` matrices for diagonal 0/±1; `dtype torch.float32` | same | ✔ |
| 28 | row 3 before/after `[…, 0.0, 0.0]`; row sums `[0.1665, 0.334, 0.5037, 0.6688, 0.8357, 1.0]`; renormalised all `1.0`; `True`; 83 % shrink from `0.1665` | same; `1-0.1665 = 0.8335` re-derived; unnormalised context `= 0.1665 × value0` verified, no exception | ✔ |
| 30 | `-inf` matrix; softmax `1.0000 / 0.7109 / 0.2891 / 0.3333 …`; `masked_fill_ only supports boolean masks, but got mask with dtype float` | same (printed by cell 29) | ✔ |
| 32 | `torch.bool`; `requires_grad False`; `state_dict ['mask']`; `named_buffers ['mask']`; `named_parameters []`; plain attr absent `True` | same | ✔ |
| 34 | dropout matrix; row sums `[8.0, 4.0, 10.0, 6.0, 6.0, 8.0]`; eval unchanged `True`; survivor `2.0 = 1/(1-0.5)` | same | ✔ |
| 36 | `(2, 6, 4)`; `trainable parameters: 36`; rows 0..4 unchanged `True`; last row changed `True`; no-slice error `8` vs `6` | same; `3×3×4 = 36`; slice error reproduced verbatim | ✔ |
| 42 | `(2,6,12)`, `(2,6,3,4)`, `(2,3,6,4)`; strides `(72,12,4,1)` → `(72,4,12,1)`; `28.0` both | same | ✔ |
| 44 | view error verbatim; `contiguous().view -> (6, 6, 4)`; `is_contiguous` `False`→`True`; values preserved `True` | same | ✔ |
| 46 | `q,k,v (2,3,8,4)`; `scores (2,3,8,8)`; head-0 row-0 one-hot; every head's rows sum `True`; merged `(2,8,12)`; `(H,T,T) -> (2,3,8,8)`; `(B,T,T)` error verbatim | same; `sums.numel() = 48 = 2·3·8` | ✔ |
| 50 | `(2,8,12)`; `588 = 3·144 + 144 + 12`; head 0 ≠ head 1/2 `False` | same; arithmetic re-derived | ✔ |
| 52 | `step-by-step reference agrees: True`; `largest difference: 0.0` | same | ✔ |
| 54 | `d_out(10) must be divisible by num_heads(3)`; `sequence of 9 tokens exceeds context_length 8`; `shape '[2, 8, 3, 3]' is invalid for input of size 160` | same (all three printed by cell 53) | ✔ |
| 56 | train `False` / eval `True`; rows 0..1 unchanged `True`; rows 3.. changed `True`; causal frozen `True`; NaN `True` | same | ✔ |
| 61 | `0.03125`/`1.0`/`0.3333`/`10.67`; `0.1873`→`0.1768`; `(6,4)`; `0.3031`; `0.004509/0.00608/0.314932`; row-sum list; `(2,3,6,4)`; `(2,3,8,8)`; `0.0`; `2.0` | same | ✔ |
| 61 ex.1 | `parameters: 2360064`, `head_dim: 64`, `mask shape: (1024, 1024) dtype: torch.bool` | reproduced; `4·768² + 768` re-derived | ✔ |
| 23 solution | `the -> stars 0.1676` … `max weight per row: [0.1676, 0.1768, 0.175, 0.1694, 0.1683, 0.1726]` | byte-exact including padding | ✔ |
| 39 solution | `hidden entries: 6`; `row 0 unchanged: True`; `row 1 changed: True` | byte-exact | ✔ |
| 59 solution | `six heads: (2, 8, 12) head_dim: 2`; `three heads: …4`; `588` both; `same output: False` | byte-exact | ✔ |

**Gotcha ledger — 21 `Watch out:` callouts re-run.** Reproduce with their cells: 4 (chain history), 6 (fixed table), 12 (`sqrt(3)` vs `sqrt(4)` — verified `[1.0, 1.0, 1.0]` rows, no exception), 14 (`sqrt(768/4)`), 16 (output width from values), 18 (`cosine_similarity(4-wide, 3-wide)` raises `The size of tensor a (4) must match the size of tensor b (3)`), 20 (accumulation, now in-cell), 26 (float triangle ≠ mask), 28 (unnormalised rows shrink early tokens), 30 (float-mask error verbatim), 32 (buffers restored, not runtime state), 34 (dropout on weights ≠ renormalise), 36 (unslitted mask raises `… (8) must match … (6)`), 42 (shape hides non-contiguity), 44 (`view` after transpose raises; `.reshape` copies), 46 (mask-axis alignment, now in-cell), 48 (`head_dim` scaling, `sqrt(H)`), 50 (heads differ ≠ specialise), 52 (concatenation order — verified independently), 54 (naive `10//3` reshape), 56 (all keys hidden → NaN).

---

## 6. PDF fidelity spot-check (pages 72–113)

| Notebook claim | PDF evidence | Verdict |
| :--- | :--- | :--- |
| Cells 2/10: self-attention as a soft lookup; query/key/value roles; `softmax(QKᵀ/√d)V`; the name "scaled dot-product attention" | pdf 86 (§3.4 names scaled dot-product attention), pdf 88–95 (Wq/Wk/Wv step-by-step) | faithful |
| Cells 13/14: divide scores by `√d_k` before the softmax; rows sum to one | pdf 95–96 (compact class, `keys.shape[-1]**0.5`) | faithful |
| Cells 24/27/28/29/30: the two equivalent causal routes (zero-then-renormalise and `-inf` before softmax) | pdf 98–100 (§3.5.1, `triu` keep matrix, multiply, `row_sums = masked.sum(dim=-1, keepdim=True)`, renormalise; `masked_fill` with `-inf`) | faithful |
| Cells 25/26/29/30: `torch.tril`/`torch.triu` conventions, float-vs-bool mask distinction | pdf 97–99 (`tril` diagonal, `triu(..., diagonal=1)`, `.bool()` requirement) | faithful |
| Cells 33/34: dropout on attention weights after the softmax; survivors scaled by `1/(1-p)`; eval passes through | pdf 100–101 (§3.5.2, `Dropout(0.5)`, `ones(6,6)`, eval check) | faithful |
| Cells 41/43/45/47/49/51: one wide projection split into heads, batched 4-D matmul, transpose back, `.contiguous().view`, `out_proj`; `head_dim = d_out/num_heads` | pdf 108–111 (Listing 3.5/3.6, `view`/`transpose(1,2)`/`contiguous().view`, `out_proj`, `head_dim`) | faithful |
| Cell 47: `ValueError` if `d_out % num_heads != 0`; mask is a bool buffer | pdf 108 (`assert d_out % num_heads == 0`); `INTERFACES.md` upgrades assert → `ValueError`, float → `bool` buffer | faithful to `INTERFACES.md` (supersedes book) |

Originality: Markdown n-grams vs PDF 72–113 → **0 shared 8-, 10- and 12-grams**; prose, diagrams, analogies and exercises are freshly written. Only canonical API/attribute names (`W_query`, `W_key`, `W_value`, `out_proj`, `head_dim`, `masked_fill`, `register_buffer`) coincide, as algorithmic necessity.

---

## 7. Ownership, offline, artifacts, links

- **Ownership:** the author touched only `06_transformers/m06_01_self_attention.ipynb` (prose fixes) and `src/from_scratch_lib/book1/attention.py` (02:39:40, owned); `tests/book1/test_attention.py` retains its round-1 mtime. `book1/__init__.py` untouched and exports no attention symbol (Integrator's job). No governance/`scripts/`/`books/` write in the author window. QA wrote only refreshed outputs + this report.
- **Offline:** no network imports or calls; execution needs no network, APIs keys, gated repos or downloads.
- **Artifacts:** none used; `artifacts/tmp/m06_01_self_attention/` absent.
- **Device / seeding:** `set_seed(123)`, `DEVICE = get_device()`, both printed; every random draw that reaches output is seeded (`manual_seed` at cells 3, 11, 33, 35, 45, 49, 55); `.to(DEVICE)`/`device=DEVICE` used, no `.cuda()`; imports all in cell 1 plus the wrap-up `from_scratch_lib` import at use site in cell 60.
- **Links:** 10 relative links, 9 resolve; the one miss is the forward pointer to the queued `m06_02_transformer_block.ipynb` (advisory 1). All prerequisite links and all `referenced_gap_apis` links resolve.
- **Determinism:** independent replay matched all 23 stdout streams exactly; no leaked tracebacks except the three intentional `try/except` demonstrations (cells 29, 43, 53), which are quoted correctly.

---

## 8. Verdict

**VERDICT: PASS — 10/10 rubric points.**

The notebook validates as `nbformat` 4.5 with kernel `llm-reasoning-lab`, executes top-to-bottom on CPU in **6.4 s** (wall 7.63 s) with zero tracebacks, and replays deterministically (0/23 stdout mismatches). It teaches all four required lessons at real depth (1334–2974 words each, 2–9 code cycles, tail lesson the richest), ships every gap-API micro-lesson before production use with all referenced links resolving, holds 21 reproducing `Watch out` callouts and 5 byte-exact solution blocks, keeps prose 100% original against the PDF slice, and its promoted module matches `INTERFACES.md`, passes ruff/pytest (32 tests), and reproduces the inline class bit-for-bit. Ownership, offline, device, artifact and scratch hygiene are clean.

Both round-1 blocking fixes are confirmed: cell 20's accumulation gotcha is now demonstrated by cell 19 and cell 46's mask-alignment gotcha by cell 45, each quoting the executed result verbatim. Nine advisories (§4) remain non-blocking.

### Transition

- `review → in_review` claim by `qa-wf17-m06_01_self_attention` at `2026-12-12T21:14:56Z`.
- `in_review → ready_to_integrate` with `--review-report tasks/reviews/m06_01_self_attention.md --verified-cmd "qa execute+validate+rubric" --duration 6.4`.
- Notebook execution measured during QA: **6.4 s** (wall 7.63 s incl. `uv` startup).

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 06_transformers\m06_01_self_attention.ipynb (kernel=llm-reasoning-lab, code=27, cells=62)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 27/27 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 and 10 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 10/10 relative links resolve |
| Rewritten link labels | **PASS** — `04_autograd` -> **1.0 Tensors, computation graphs, and gradients**; `05_neural_networks` -> **1.3 Loss, gradients, and the first learning step**; the header `nn.Linear` link now points to M1.1. Headings verified verbatim |
| Referenced gap APIs | **PASS** — `nn.Linear` (owner `m01_01_neuron_classification`, §1.3 named in cell 10) has a reminder + resolving owner link; non-M0 owner links preserved: `.softmax` -> M5.3 prerequisite link, `nn.Dropout` -> `m02_02_regularization` |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 and 10 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking. Advisory (pre-existing, unchanged): the `.softmax` reminder in cells 0/10 still points to M1.2 while the manifest owner is `m05_03_attention_alignment`; the M5.3 prerequisite link is preserved and resolves. Not introduced by this migration.

