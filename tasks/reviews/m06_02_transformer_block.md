# QA Review — `m06_02_transformer_block` (M6.2 The Transformer Block and Encoder-Decoders)

- **Task:** `m06_02_transformer_block` · module **M6** · book `b1` · **PDF pages 114–149** (printed **92–127**) + `dl` **PDF 372–387** (printed **342–357**)
- **Notebook:** [`06_transformers/m06_02_transformer_block.ipynb`](../../06_transformers/m06_02_transformer_block.ipynb) — **60 cells (35 Markdown / 25 code)**, kernel `llm-reasoning-lab`, `nbformat` 4.5
- **Task flags:** `promoted_module: src/from_scratch_lib/book1/transformer.py`, `test_file: tests/book1/test_transformer.py`, `requires_fast_demo: false`, `attempts: 2/2` (this is the retry after the `qa-wf18` fail)
- **QA reviewer:** `qa-wf19-m06_02_transformer_block` — did not author this notebook. Freshness: `author_history[-1] = author-wf19-m06_02_transformer_block` ≠ reviewer id. Claimed `2026-12-12T22:15:59Z` (`review → in_review`).
- **Scope:** all 10 rubric points; full CPU execution, `validate --require-executed`, `stats`, `read-outputs`; an independent fresh-process replay of all **21** non-starter code cells diffed byte-for-byte against stored stdout; verbatim replay of all **6** runnable `<details>` snippets; **24** quoted numbers cross-checked; **16** `Watch out` gotchas re-run; `INTERFACES.md` / ruff / ruff-format / pytest / wrap-up module-vs-inline check plus an independent construction probe of the promoted classes; PDF fidelity + originality n-grams; ownership, scratch, offline, device and link audits; and a **`FAST_DEMO = False` scratch execution of the whole notebook** (offline stub for the one network call).
- **Write scopes used:** refreshed notebook outputs (`nb_tool.py execute`) + this report only. No notebook prose/code edits, no `src/`, `tests/`, `books/`, `PROGRESS.md`, governance, or git operations. QA scratch under `artifacts/tmp/` was deleted before the transition.
- **Result:** **PASS — 10/10.** The blocking defect from round 1 (`cell 40` left `records` unbound on the `FAST_DEMO = False` path) is fixed and independently re-executed end-to-end. Routed to `ready_to_integrate`; nine non-blocking advisories are listed in §8.

---

## 1. Measured runtime, validation, stats

| Check | Command | Result |
| :--- | :--- | :--- |
| Execution | `uv run python scripts/nb_tool.py execute 06_transformers/m06_02_transformer_block.ipynb --device cpu --timeout 60` | `EXECUTED … in 8.8s (device=cpu, timeout/cell=60s)`, exit 0; wall clock incl. `uv` startup **10.03 s** |
| Validation | `uv run python scripts/nb_tool.py validate … --require-executed` | `PASS 06_transformers\m06_02_transformer_block.ipynb (kernel=llm-reasoning-lab, code=25, cells=60)` |
| Stats | `uv run python scripts/nb_tool.py stats … --json` | JSON below |
| Outputs | `uv run python scripts/nb_tool.py read-outputs …` | 21 non-starter code cells carry stored stdout; **0 tracebacks**; 4 starter cells (13, 25, 37, 55) are comment stubs; cells 32/44 are class definitions and print nothing (their walkthroughs are 33/45) |
| Independent replay | fresh process, all 21 non-starter code cells `exec`'d in order, stdout diffed vs stored | **0 mismatches, 0 exceptions** → deterministic |
| Solutions | all runnable `<details>` snippets replayed verbatim (cells 14, 26, 38, 56, and both cell-59 exercises) | **6/6 byte-exact** |
| Promoted module | `uv run ruff check src/from_scratch_lib/book1/transformer.py tests/book1/test_transformer.py` | `All checks passed!` (exit 0) |
| Formatting | `uv run ruff format --check …` | `2 files already formatted` (round-1 advisory A2 cleared) |
| Promoted tests | `uv run pytest tests/book1/test_transformer.py -q` | **41 passed** (exit 0; 41 dots, 41 collected; second run identical) |
| Full-scale path | whole notebook re-executed as a scratch copy with `FAST_DEMO = False`, `datasets.load_dataset` stubbed offline | **end-to-end OK in 51.6 s**, no exception (§7) |

```json
{
  "total_cells": 60,
  "markdown_cells": 35,
  "code_cells": 25,
  "markdown_words": 8806,
  "avg_words_nontrivial_markdown": 251.6,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 25,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "06_transformers\\m06_02_transformer_block.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

Budget: **8.8 s ≪ 60 s** on CPU, zero tracebacks, exit 0. `set_seed(123)` + `DEVICE = get_device()` are in cell 1 and the cell prints `torch: 2.15.0+cpu` / `device: cpu` exactly as `STYLE_GUIDE.md` §3 requires; QA forced `cpu` through `LLM_LAB_DEVICE=cpu`. `execution_count` runs 1–25 with no gaps.

### Depth floors (`STYLE_GUIDE.md` §5), measured per lesson

| Lesson | cells | Markdown words¹ | non-starter code cells | `Watch out` | `<details>` | starter | diagram |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- |
| 6.5 The transformer block (cell 3) | 3–14 | 1351 | 4 (4, 6, 8, 10) | 4 | 1 (14) | 13 | cell 3 |
| 6.6 Positional encodings (cell 15) | 15–26 | 1612 | 4 (16, 18, 20, 22) | 3 | 1 (26) | 25 | cell 15 |
| 6.7 Encoder-decoder transformers (cell 27) | 27–38 | 1328 | 4 (28, 30, 32, 34) | 4 | 1 (38) | 37 | cell 27 |
| 6.8 Training a transformer for sentiment (cell 39) | 39–58 | 2189 | 8 (40, 42, 44, 46, 48, 50, 52, 58) | 5 | 1 (56) | 55 | cell 39 |
| Wrap-up (cell 59) | 59 | 412 | 0 | – | 1 (book exercises) | – | 0 |

¹ Fenced code/diagram blocks and `$…$` removed, so this under-counts versus `stats` (`8806`). Totals: **≥ 2000 words**, **4 ASCII diagrams** (floor 3, ≥ 1 per lesson), **16 `Watch out` callouts**, **5 `<details>`** (4 lesson solutions + wrap-up exercises with 2 snippets), **exactly 4 starter cells**, **0 stub markers**, balanced `$` parity in every Markdown cell. All four required lesson headings appear verbatim at cells **3, 15, 27, 39**. Longest code cell: **cell 42 = 40 total / 30 non-blank lines** (at, not over, the 40-line hard ceiling); cells 8 (38), 22 (39), 32 (32), 44 (35) are class/fixture definitions above the 25-line target but explicitly justified by their walkthroughs (advisory A5).

---

## 2. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed`: `PASS (kernel=llm-reasoning-lab, code=25, cells=60)`; `nbformat 4.5`; all 60 cells parse; 4 starter cells are pure comment stubs; `execution_count` 1–25 contiguous. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | **8.8 s** (wall 10.03 s), exit 0, `tracebacks: 0`; cell 1 prints `torch: 2.15.0+cpu` / `device: cpu`; fresh-process replay of all 21 non-starter cells reproduces stored stdout with **0 mismatches / 0 exceptions**. The only `try/except` sites (6, 8, 18, 22, 30, 46) deliberately print the real messages. |
| 3 | Every `required_lessons` item present, incremental depth, no rushed tail, no stubs, no >40-line wall | **PASS** | Headings at **3 / 15 / 27 / 39** = the four manifest titles verbatim. 1351 / 1612 / 1328 / 2189 words, 4 / 4 / 4 / 8 code cycles — **the tail lesson is the richest**. `stub_markers: []`; longest cell 40 total lines (cell 42) and 37 non-blank (cell 22), at/under the 40-line ceiling. |
| 4 | `owned_gap_apis` micro-lesson before production use; `referenced_gap_apis` reminder + working link | **PASS** | `positional encoding`: learned-vs-sine comparison 15, toy sieve/`nn.Embedding` 16–17, sine/cosine table 18–19, permutation experiment 20–21, before module **22**. `nn.TransformerEncoderLayer`: toy layer + repr + `batch_first` failure 30–31, before production use 32/44/58. `encoder-decoder transformer`: three-family diagram 27, toy self/cross-attention 28–29, assembly 32–35. Referenced `nn.Dropout`, `nn.LayerNorm`, `residual connections` each have a one-sentence reminder in header cell 0 with a link that resolves (`../02_training/…`); `MultiHeadAttention` remains linked to M6.1. |
| 5 | Walkthroughs accurate; claims about executed behaviour/output match stdout; concrete reproducing gotchas | **PASS** | All 21 non-starter cells are followed by a walkthrough; every digit-bearing quoted block matches stored stdout / replay (§4). Gotchas are demonstrated **by the cell above** with the real message printed: 6 (`16` vs `64`), 8 (`13 tokens exceeds context_length 12`), 18 (`expanded size (2) … existing size (4)`), 22 (width 12 vs 8, 20 vs 16, un-sliced `4` vs `16`), 30 (`embed_dim must be divisible by num_heads`, `batch_first` same-shape/different-numbers), 46 (`every row needs at least one non-pad token` **and** the measured `pooled values all NaN: True`), 52 (measured gradient doubling). The round-1 un-executed NaN counterfactual is now executed. One wording imprecision (cell 47 "three identical" pad keys) is a measured advisory A1 — the behavioural point it explains reproduces. |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | 6.5: 12 / 13 / 14; 6.6: 24 / 25 / 26; 6.7: 36 / 37 / 38; 6.8: 54 / 55 / 56. 4 takeaways, 4 "Try it yourself", exactly 4 starter stubs, 5 `<details>` (4 solutions + wrap-up exercises). All 6 runnable solution snippets replay byte-exactly. |
| 7 | Fresh original prose, ASCII diagrams on flow changes, balanced renderable LaTeX | **PASS** | 4 aligned diagrams at flow/shape changes (3 pre-LN block, 15 embedding+positions, 27 three architecture families, 39 sentiment pipeline). `$` parity even in every Markdown cell; no unbalanced `\begin`/`\end`. Originality vs the cited slices: **0 shared 8-, 10- and 12-grams**; the 3 shared 6-grams are only the quoted PyTorch message `must be divisible by num heads` and numeric label runs (`0 1 0 0 0 1`). |
| 8 | Artifact I/O via `get_artifacts_dir()`, device via `get_device()`, `FAST_DEMO = True` and faithful `else:` both valid | **PASS** | Fast path clean: fixture under `get_artifacts_dir("fixtures/m06_02_sentiment")` [40] (4 219 B `tiny_imdb.json`, `text`/`label` keys, 48 rows), `set_seed(123)` + `DEVICE = get_device()` [1], no `.cuda()`/`sys.path`/`os.chdir`/absolute paths/bare `except:`/network on the executed path; all tensors/models moved with `.to(DEVICE)`/`device=DEVICE`. **The `else:` branch is now complete**: [40] binds `records` on both paths, and a scratch copy with `FAST_DEMO = False` runs **cells 1→58 end-to-end** with no exception (§7). Round-1 blocking fix verified. |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md`, pass ruff + pytest, inline match | **PASS** | `INTERFACES.md` §`book1/transformer.py`: `PositionalEncoding(context_length, emb_dim)` with `(B,T,C)→(B,T,C)` and `TransformerClassifier(vocab_size, context_length, emb_dim, n_heads, n_layers, num_classes, drop_rate=0.1)` returning `(B,num_classes)` float32, mean-pooling valid positions — module matches exactly (independently constructed: buffer `pe (1,T,C)` non-trainable, table equals the independent formula, `ValueError` messages name offending values, pure-pad row rejected; `PAD_TOKEN_ID = 0`). `ruff check` clean, `ruff format --check` clean, `pytest` **41 passed**. Wrap-up [58] loads the inline `state_dict` into the promoted classes and prints `position tables identical: True`, `parameter names identical: True`, `library matches inline bit-for-bit: True`, `logits shape: (4, 2)`. `book1/__init__.py` does not export the new classes (Integrator's job). |
| 10 | `./books/` and governance untouched; `artifacts/tmp/<task>/` cleaned | **PASS** | Files modified in the author window (`22:06:02–22:13:16Z` = local `03:36:02–03:43:16`): only `tests/book1/test_transformer.py` (03:37:36) inside it; `src/from_scratch_lib/book1/transformer.py` 03:06:17 is the round-1 write and was not touched again; `book1/__init__.py` 02:59:14 predates the claim. `books/` newest `2026-12-12 13:13:14`; governance (`AGENTS/STYLE/INTERFACES/CURRICULUM/pyproject/uv.lock`) all `12-12`; `PROGRESS.md` 03:34:38 is a render by another role outside the window. No `artifacts/tmp/m06_02_transformer_block/` existed and QA's own scratch dir was deleted before the transition. |

---

## 3. Cross-checked numbers — quoted vs executed (24 checks)

Every value was matched against `read-outputs`; the independent replay reproduced each cell's stdout byte-for-byte, and all six `<details>` snippets were executed verbatim.

| Cell | Quote | Executed value | Match |
| ---: | :--- | :--- | :--- |
| 1 / 2 | `torch: 2.15.0+cpu`, `device: cpu`, config `batch 2 / ctx 12 / emb 16 / heads 2 / layers 2 / drop 0.1 / classes 2 / epochs 6 / lr 0.002` | same dict | ✔ |
| 5 | row means before `[4.04, 5.49, 4.72]`; largest after `3.3e-07`; variances `[1.0, 1.0, 1.0]`; `weight=2` → `[4.0, 4.0, 4.0]`; wrong axes `[-0.348, 0.362, -0.015]` / `[0.812, 0.516, 1.419]` | same | ✔ |
| 7 | `feed-forward parameters: 2128`; `attention parameters: 1040`; `2.05`; residual error `16` vs `64` verbatim | same; `8·16²+5·16 = 2128`, `4·16²+16 = 1040` re-derived | ✔ |
| 9 | `block_out (2, 6, 16)`; `d_in=16, d_out=16, head_dim=8`; `13 tokens exceeds context_length 12` | same | ✔ |
| 11 | eval passes `True`; train passes `False`; token-3 edit leaves token-0 `True`; silenced block returns input `True` | same | ✔ |
| 14 solution | `stack parameters: 9696` | byte-exact; `3 × 3232 = 9696` | ✔ |
| 17 | `lookup(indices) (3, 3)`; table `(6, 3)`; `18` parameters | same; `6 × 3 = 18` | ✔ |
| 19 | `positions (16, 1)`, `frequencies (4,)`, `table (16, 8)`; `[1.0, 0.1, 0.01, 0.001]`; rows 0–2; norms `[2.0]`; `16` distinct; learned `128`; `requires_grad: False`; odd-width error verbatim | same; `16×8 = 128`, `√4 = 2`, `sin(1)=0.841`, `cos(1)=0.54`, `sin(2)=0.909`, `cos(2)=-0.416` | ✔ |
| 21 | attention alone permutation-equivariant `True`; positions change the answer `True` | same | ✔ |
| 23 | `pe (1, 16, 8)`; `encoded (1, 6, 8)`; buffer `['pe']`; `state_dict` `True`; width/length/`[:T]` errors verbatim | same | ✔ |
| 26 solution | `rows 0..5: [1.0, 0.884, 0.641, 0.491, 0.567, 0.79]` | byte-exact | ✔ |
| 29 | self weights `(1, 3, 3)`; cross weights `(1, 3, 5)`; rows sum `[1.0, 1.0, 1.0]` | same | ✔ |
| 31 | `3280` parameters; `norm_first: True`; `(1, 3, 16)`; `same numbers as batch_first=True: False`; divisibility error | same; `3280 − 3232 = 48` = the qkv biases | ✔ |
| 33 / 35 | `source (2, 6)`, `target (2, 4)`, `logits (2, 4, 20)`, cross weights `(2, 4, 6)`, swapped `(2, 6, 4)` | same | ✔ |
| 38 solution | `logits: (1, 6, 20)`; `cross-attention weights: (1, 6, 6)` | byte-exact | ✔ |
| 41 | `48` reviews, `24` / `24`, labels `[1, 0, 1, 0, 1, 0]`, first review string, `49 | 48` | same (fixture inspected: 48 records, 24/24, all 9 tokens) | ✔ |
| 43 | vocabulary `23`; `train ids (38, 12)` / labels `(38,)`; `38 | 10`; pads `[3, 3, 3, 3]`; unseen `[]`; decoded first row | same; both splits contain labels 0 and 1; all 48 reviews are 9 tokens | ✔ |
| 46 | `keep.sum(dim=1): [[0.0], [0.0]]`; `pooled values all NaN: True` | same (newly executed in round 2) | ✔ |
| 47 | `every row needs at least one non-pad token to pool over` | same (two stored streams concatenate with the single space quoted) | ✔ |
| 49 | `parameters: 6994`; `train 0.526 | validation 0.3` | same; `368+6560+32+34 = 6994` | ✔ |
| 51 | epochs `0.7090, 0.5636, 0.4080, 0.1409, 0.0539, 0.1450`; after `train 1.0 | validation 1.0` | same | ✔ |
| 53 | probabilities `0.993`, `0.0088`, `0.9903`; labels 1/1, 0/0, 1/1; `second backward … doubles the gradient: True` | same | ✔ |
| 56 solution | `trainable parameters: 434`; validation `1.0` before/after | byte-exact; `368+32+34 = 434`, `6994−434 = 6560` | ✔ |
| 58 | `position tables identical: True`; `parameter names identical: True`; `library matches inline bit-for-bit: True`; `logits shape: (4, 2)` | same | ✔ |
| 59 | `2128` / `1040` / `2.05`; `(2, 6, 16)`; `3280`; `(2, 4, 20)` / `(2, 4, 6)` / `(2, 6, 4)`; `48` reviews; `6994`; `0.3 → 1.0`; `0.993/0.0088/0.9903` | all same | ✔ |
| 59 ex.1 | `attention: 2360064`; `feed-forward: 4722432`; `ratio: 2.0` | byte-exact; `4·768²+768`, `8·768²+5·768` | ✔ |
| 59 ex.2 | `attention dropout: 0.0`; `shortcut dropout: 0.25` | byte-exact | ✔ |

**Gotcha ledger — all 16 `Watch out:` callouts re-checked.** Proven by their cells: 5 (wrong normalized axis), 7 (residual into the widened tensor), 9 (context limit inherited from the mask buffer — `attention.py` really registers the causal buffer and raises that message), 11 (`eval()` needed for determinism/causality asserts), 19 (odd-width cosine mismatch), 21 (positions are an addition, not attention), 23 (forgetting the `[:T]` slice), 29 (head-averaged weights), 31 (`batch_first` silent mis-read), 33 (flag is load-bearing), 35 (swapped Q vs K/V is legal), 41 (fixture rewritten every run), 43 (id 0 does two jobs), 47 (padding mask is keys-only; guard prevents NaN), 51 (loss vs accuracy disagree), 53 (missing `zero_grad` doubles the gradient). QA independently re-ran cell 47's counterfactual: dropping `src_key_padding_mask` changes the logits by up to **1.45** and makes pad keys receive **3.03** of the nine real queries' attention mass — the gotcha's mechanism reproduces; only its word "identical" is imprecise (advisory A1).

---

## 4. PDF fidelity spot-check and originality

| Notebook claim | PDF evidence | Verdict |
| :--- | :--- | :--- |
| Cells 3/6/8/10: pre-LN block = attention + position-wise FF (4× width), two shortcuts, shape-preserving | `b1` PDF 114–149 (ch. 4: LayerNorm, GELU, FeedForward, shortcut connections, `TransformerBlock` with `norm1`/`norm2` before each sub-layer) | faithful |
| Cells 15/18/19/22: fixed sine/cosine table, `PE_{i,2j} = sin(i / 10000^{2j/C})`, zero parameters, rows of equal norm | `dl` PDF ~383 (sine/cosine positional encodings, explicit `PE` definition); `b1` ch. 4 uses learned `pos_emb` — the notebook correctly presents both families | faithful |
| Cells 27/28/29/32/34: encoder-only vs decoder-only vs encoder-decoder; cross-attention rectangular `(T, S)` | `dl` PDF ~375 (classical encoder-decoder; encoder-only for classification; decoder-only for generation), 373–374 (multi-head attention shapes) | faithful |
| Cells 39/40/42/44/50: IMDb-style `text`/`label` corpus, encoder-only classifier, masked mean-pool | `dl` PDF 375–384 (`load_dataset("imdb")`, `train_test_split(test_size=0.2, stratify_by_column="label", seed=42)`, `text`/`label`, encoder-only, masked batch indices) | faithful |
| Cell 40 `else:` branch: IMDb train split via `load_dataset("imdb")` + same 80/20 stratified split | `dl` PDF 375–376 listing shows exactly `load_dataset("imdb")` then that `train_test_split` call | faithful |
| Cell 1 `else:` config: 300 width, 12 heads, 4 layers, dropout 0.1, batch 8, lr 1e-4, 5 epochs | `dl` listing: `TransformerEncoderModel(vocab_size=len(vocab), num_features=300, num_heads=12, feedforward_dim=512, num_layers=4, out_dim=1, dropout=0.1)`, `batch_size=8`, `dl.AdamW(lr=1e-4)`, `dl.Trainer(max_epochs=5)` | faithful (FF width / 2-class head / 512 context differ → advisory A7) |

**Originality:** notebook Markdown (7 817 prose tokens after stripping fences/LaTeX) vs the cited slices of `b1` 114–149 + `dl` 372–387 (16 982 tokens) → **0 shared 8-grams, 0 shared 10-grams, 0 shared 12-grams**, 3 shared 6-grams that are only a quoted PyTorch exception phrase and numeric label runs. Only canonical API/attribute names (`LayerNorm`, `GELU`, `TransformerBlock`, `pos_enc`, `MultiHeadAttention`, `PE`) coincide, as algorithmic necessity ("what to collect vs what to make of it", the "quiet two-layer network", "bag of vectors" analogies are freshly written).

---

## 5. `FAST_DEMO = False` scratch execution (round-1 blocking fix re-verified)

The notebook ships a `FAST_DEMO` / `else:` pair and advertises the flip at cells 1, 2, 39, 41 and 54, so the full-scale path is part of the delivered contract even though `requires_fast_demo: false`. QA copied the notebook to scratch, flipped **only** `FAST_DEMO = True` → `False`, and executed every code cell in a fresh process. The single network call (`datasets.load_dataset("imdb")`) was replaced by an offline stub with the same API surface (`DatasetDict["train"].train_test_split(test_size=0.2, stratify_by_column="label", seed=42)` → rows with `text`/`label`), because the host has no network.

- **Result: end-to-end OK in 51.6 s, no exception**, config `{'batch_size': 8, 'context_length': 512, 'emb_dim': 300, 'n_heads': 12, 'n_layers': 4, 'drop_rate': 0.1, 'num_classes': 2, 'epochs': 5, 'learning_rate': 0.0001}`.
- Cell 40 now prints the coherent pair on both paths — fast: `reviews in memory after appending to the list: 49 | reviews read from disk: 48`; full-scale scratch: `corpus: IMDb training split`, `reviews: 32`, … `reviews in memory after appending to the list: 33 | reviews read from disk: 32`. The round-1 `NameError: name 'records' is not defined` is gone; cell 41's claim that the pair stays "one more in-memory review than the corpus holds" is therefore true at both scales.
- Downstream stayed on the same code path at full scale: cell 48 `parameters: 4344302` / accuracy printed; cell 50 trained 5 epochs (45.5 s); cell 52 printed predictions; cell 58 `library matches inline bit-for-bit: True`. This validates cell 2's "different scale, not a different code path" and cell 54's "same at width 16 and at width 300".

---

## 6. Ownership, offline, artifacts, device, links

- **Ownership:** round-2 author window `22:06:02–22:13:16Z` (local `03:36:02–03:43:16`) contains only `tests/book1/test_transformer.py` (03:37:36) — the ruff-format fix. `src/from_scratch_lib/book1/transformer.py` (03:06:17) and the notebook's round-2 content edits sit in the round-1 / author-owned scope. No `books/`, governance, `scripts/`, `PROGRESS.md`, `pyproject.toml` or other task's files were touched in the window (repo-wide mtime sweep `03:30–03:50` shows only the author's test file plus other agents' own artifacts/reviews). `book1/__init__.py` predates the claim and does not export the new classes (Integrator's job).
- **Offline:** the executed path performs no network access — the fixture is generated under `get_artifacts_dir("fixtures/m06_02_sentiment")` (4 219 B `tiny_imdb.json`, `text`/`label`, same loader roles) and read back; grep finds **0** occurrences of `requests`, `urllib`, `huggingface_hub`, `hf_hub`, `socket`, `from_pretrained`, `http`, API keys or absolute paths anywhere in the notebook. The only network call (`datasets.load_dataset`) sits in the non-executed `else:` branch, which is allowed for full-scale paths.
- **Device / seeding:** `set_seed(123)` + `DEVICE = get_device()` in cell 1, both printed; every random draw that reaches output is seeded (`manual_seed` at 4, 6, 8, 10, 16, 20, 28, 30, 34, 46, 48); tensors/models moved with `.to(DEVICE)` / `device=DEVICE`; no `.cuda()`, `sys.path`, `os.chdir`, bare `except:`.
- **Artifacts:** the only I/O location is `get_artifacts_dir(...)` [40]; `artifacts/tmp/m06_02_transformer_block/` never existed; QA's scratch (`artifacts/tmp/m06_02_qa/`, incl. the `FAST_DEMO=False` copy) was deleted before the transition.
- **Links:** 6 distinct relative targets; **5 resolve** (`m06_01_self_attention.ipynb`, `../01_learning/m01_02_mlp_multiclass.ipynb`, `../02_training/m02_02_regularization.ipynb`, `../02_training/m02_03_normalization_init.ipynb`, `../07_llm_pipeline/m07_02_dataset_embeddings.ipynb`). The single miss is the wrap-up forward pointer to the not-yet-authored `m06_03_vision_transformer.ipynb` (advisory A3). Every prerequisite and every `referenced_gap_apis` target resolves.

---

## 7. Advisories (non-blocking)

1. **Cell 47 words "three identical … keys" are not literally true.** After the embedding **and** the position table the three pad vectors are distinct — QA measured **3 distinct of 3** for validation row 0. The gotcha's mechanism still reproduces (without `src_key_padding_mask` the logits move by up to `1.45` and pads absorb `3.03` of the nine real queries' attention mass), so this is a wording fix, not an execution defect: prefer "three ordinary-looking keys that carry no word".
2. **Cell 49 "five orders of magnitude smaller than GPT-2"** overstates: `6994` vs GPT-2-small ≈ `124M` is **4.25** orders (factor ≈ 17 700). "More than four orders" would be exact. Not executed output → advisory.
3. **Wrap-up forward link** `m06_03_vision_transformer.ipynb` does not resolve yet (M6.3 is queued, not authored). Established repo convention accepts forward pointers (same advisory as the `m06_01` review).
4. **JIT micro-lesson ordering** is Code→MD (16→17, 18→19, 28→29, 30→31) rather than §7's MD→Code→MD. The paragraph, output walkthrough and "why the next code needs it" are all present and each API is taught before production use, so the requirement is met (same advisory as `m06_01` A2).
5. **Cell sizes:** cell 42 is 40 total lines (30 non-blank) — at the 40-line hard ceiling; cells 8 / 22 / 32 / 44 are 32–39 total lines, above the 25-line target as class/fixture definitions. All are fully walked through.
6. **Cell 58 (library check) has no dedicated line-by-line walkthrough**; cell 59 recaps its four results in prose. Acceptable (same pattern as `m06_01`).
7. **Full-scale fidelity beyond the verified fix:** `feedforward_dim` is `4 × emb_dim = 1200` where `dl`'s listing uses `512`, the head is 2-class cross-entropy where `dl` uses `out_dim=1` + BCE, and `context_length=512` is a course convention (`dl` pads per batch with a mask). The advertised scale keys (300 / 12 heads / 4 layers / dropout 0.1 / batch 8 / lr 1e-4 / 5 epochs) do match the `dl` listing; the deviations follow `b1`'s block design.
8. **Cell 59 exercise 2's prose** says the book's block reuses one `drop_rate` "in three places: the attention weights, the embedding dropout, and the two shortcut drops" — in `b1` the embedding dropout lives in `GPTModel`, not the block being subclassed. The printed output (`0.0`, `0.25`) is correct; the sentence is just loose.
9. **Cell 46's stdout is split across two stream records** (`two rows of pure padding ->` then the message); cell 47 quotes them on one line. That is exact `print` rendering (space-joined), not a mismatch.

---

## 8. Verdict

**VERDICT: PASS — 10/10 rubric points.**

The notebook validates as `nbformat` 4.5 with kernel `llm-reasoning-lab`, executes top-to-bottom on CPU in **8.8 s** (wall 10.03 s) with zero tracebacks and exit 0, replays deterministically (0/21 stdout mismatches, 0 exceptions), and teaches all four required lessons at real depth (1351 / 1612 / 1328 / **2189** words, 4/4/4/8 code cycles, richest tail lesson). Every `owned_gap_api` has a toy micro-lesson before production use with all referenced links resolving; all 24 cross-checked numbers and all 16 gotchas match executed output (the round-1 un-executed NaN counterfactual is now measured); all six runnable solution snippets replay byte-exactly; prose is 100 % original against the cited PDF slices; ownership, offline, device, artifact and scratch hygiene are clean. The promoted module matches `INTERFACES.md` exactly, passes `ruff check` + `ruff format --check` + **41** pytest tests, and reproduces the inline model bit-for-bit in the wrap-up cell.

**The round-1 blocking defect is fixed and re-verified.** A scratch copy with `FAST_DEMO = False` (only that literal flipped, IMDb loader stubbed offline) now runs cells 1→58 end-to-end in 51.6 s with no exception; cell 40 binds `records` on both paths and prints a coherent in-memory-vs-disk pair (`33 | 32` at full scale, `49 | 48` on the default path, unchanged).

Nine advisories (§7) are non-blocking; A1 (cell 47 wording) and A2 (cell 49 order-of-magnitude phrase) are one-line prose fixes that can ride along with any later revision.

### Transition

- `review → in_review` claim by `qa-wf19-m06_02_transformer_block` at `2026-12-12T22:15:59Z`.
- `in_review → ready_to_integrate` with `--review-report tasks/reviews/m06_02_transformer_block.md --verified-cmd "qa execute+validate+rubric" --duration 8.8`.
- Notebook execution measured during QA: **8.8 s** (wall 10.03 s incl. `uv` startup); full-scale (`FAST_DEMO=False`) scratch execution **51.6 s**.
