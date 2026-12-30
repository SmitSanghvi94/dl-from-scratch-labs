# QA Review — `m06_05_qwen3_primitives` (M6.5 Modern LLM Blocks: Qwen3 Primitives) — attempt 2 (final)

- **Task:** `m06_05_qwen3_primitives` — status `in_review`, attempts 2/2
- **Notebook:** [`06_transformers/m06_05_qwen3_primitives.ipynb`](../06_transformers/m06_05_qwen3_primitives.ipynb) (71 cells: 43 md / 28 code)
- **Promoted module / test:** [`src/from_scratch_lib/book2/qwen3_layers.py`](../src/from_scratch_lib/book2/qwen3_layers.py) / [`tests/book2/test_qwen3_layers.py`](../tests/book2/test_qwen3_layers.py)
- **QA agent:** `qa-m06-05-final` — fresh vs `author_history[-1] = author-fix-m06-05`
- **Date:** 2026-12-13 (Asia/Calcutta) · audit scope: re-verification of the author's five prose fixes + full 10-point rubric, with **every** gotcha re-executed
- **Verdict:** **PASS — 10/10 rubric points.** Every claim about executed behaviour/output now reproduces, including all five claims the previous QA rejected.

---

## 1. Mechanical checks

| Check | Command | Result |
| :--- | :--- | :--- |
| Execution | `uv run python scripts/nb_tool.py execute 06_transformers/m06_05_qwen3_primitives.ipynb --device cpu --timeout 60` | **EXECUTED in 6.4 s** (wall 7.56 s), 0 tracebacks, exit 0 |
| Execution (repeat) | same, second run | **EXECUTED in 6.2 s**; stdout identical to the first run after normalising `nb_tool`'s stream-message grouping → **deterministic** |
| Validation | `… nb_tool.py validate … --require-executed` | **PASS** — `kernel=llm-reasoning-lab, code=28, cells=71` |
| Stats | `… nb_tool.py stats … --json` | snapshot below |
| Outputs | `… nb_tool.py read-outputs …` | 28/28 non-starter code cells carry executed outputs; every quoted `text`/`text` fence checked against stdout |
| ruff | `uv run ruff check src/from_scratch_lib/book2/qwen3_layers.py tests/book2/test_qwen3_layers.py` | **All checks passed!** |
| pytest | `uv run pytest tests/book2/test_qwen3_layers.py` | **43 passed in 1.91 s** |
| Wrap-up module check | cells 65–69 | imports the promoted module; same-seed construction + `load_state_dict`; `RMSNorm/RoPE/SwiGLU/GQA matches the library: True`, `GQA matches bit-for-bit: True`, `max abs difference: 0.000e+00` |

### `stats` JSON

```json
{
  "total_cells": 71,
  "markdown_cells": 43,
  "code_cells": 28,
  "markdown_words": 10636,
  "avg_words_nontrivial_markdown": 247.3,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 28,
  "tracebacks": 0,
  "has_fast_demo": false,
  "stub_markers": [],
  "path": "06_transformers\\m06_05_qwen3_primitives.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

---

## 2. Attempt-2 re-verification of the five fixed claims (the previous FAIL)

All five were re-executed independently (not by trusting the stored outputs). Each now matches the prose.

| # | Cell | Previous defect | Re-executed result | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **4** | `x + eps` claimed to still produce `nan` | `x+eps row: [9.999999974752427e-07 × 6]`; `RMS of (x+eps): 9.999999974752427e-07`; `ratio (x+eps)/RMS: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]`; `is nan present: False`. New prose: "the zero row becomes six copies of the same tiny constant (`1e-06`) … normalizing returns a constant row of `1.0` with no `nan` in it. A model would train on a constant feature, which is a different bug" — **exact match** | **fixed** |
| 2 | **32** | "four distinct angles … halves no longer turn together" | `x * cos_table[:, :4]` on a `(1, 1, 6, 8)` head raises `RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 3` — quoted **verbatim** in the cell | **fixed** |
| 3 | **49** | swapped head counts claimed to "still run" | `GroupedQueryAttention(..., num_heads=2, num_kv_heads=4)` → `ValueError: num_heads (2) must be divisible by num_kv_heads (4)`; `(8, 16)` → `ValueError: num_heads (8) must be divisible by num_kv_heads (16)`. Prose now quotes the guard and the exact message | **fixed** |
| 4 | **34** | diagonal counts contradicted cell 33 stdout | Cell 33 / replay: `offset 0: [-7.781771, -7.781771, -7.78177, -7.78177, -7.78177]`, `offset 1: [-6.064182, -6.064181, -6.064181, -6.064181, -6.064181]`, `offset 2: [-1.129068, -1.129068, -1.129069, -1.129069]`, `offset-1 spread: 9.537e-07`. Cell 34 now quotes all three diagonals **value for value** plus "constant to within the last printed digit" | **fixed** |
| 5 | **30** | "The next cell shows … a `(2, 2)` grid" (grid was the previous cell) | Cell 29 prints `angles: shape=(2, 2)`; cell 31 builds the `(64, 4)` / `(64, 8)` tables. Prose now reads "The cell **above** shows what they do to a `(2, 2)` grid of angles" → correct | **fixed** |

---

## 3. Gotcha sweep — all 20 `> **Watch out:**` callouts re-executed

| Cell | Gotcha claim | Measured | OK |
| :--- | :--- | :--- | :--- |
| 4 | `x+eps` ⇒ constant `1.0`, no `nan`; eps must be inside `rsqrt` | see §2.1 | ✅ |
| 7 | unit RMS ≠ unit variance; row with mean `0.982` is mostly a constant offset | implied `var = 1 − 0.982² = 0.0357` (std `0.1889`), i.e. 96.4 % of the mean-square is the mean | ✅ |
| 9 | dropping the cast-back returns `float32` | `dtype if the cast-back were missing: torch.float32` (printed) | ✅ |
| 11 | one checkpoint cannot be loaded into the other | `layer→rms` and `rms→layer` both raise `RuntimeError`, e.g. `Unexpected key(s) in state_dict: "shift"` (see A2 for wording) | ✅ |
| 17 | SiLU leaks more negative tail than GELU; `SiLU'(0)=0.5`, `ReLU'(0)=0` | `SiLU: [-0.1423, -0.2689, -0.1888, …]` vs `GELU: [-0.004, -0.1587, …]`; grads `[0.0, 0.0, 1.0]` / `[0.495, 0.5, 0.505]` | ✅ |
| 19 | gate/content width mismatch cannot broadcast | `torch.ones(1,16) * torch.ones(1,32)` → `RuntimeError: The size of tensor a (16) must match the size of tensor b (32) at non-singleton dimension 1` | ✅ |
| 22 | `hidden_dim` default `2731` ≠ Qwen3 config `3072` | printed `default hidden width for dim=1024: 2731`; `qwen3_06b["hidden_dim"] = 3072` | ✅ |
| 24 | parameter ratio is not a universal fact (`0.75` vs `0.9961`) | printed `0.75` and `0.9961` | ✅ |
| 30 | `float32` in / out; `-0.0` entries; changing `theta` changes last bits so `==` would reject | `cosines: [[1.0, -0.0], [-1.0, 0.0]]`, `sines: [[0.0, 1.0], [-0.0, -1.0]]`; `theta=1e4` vs `1e6` → `cos rows equal: False` | ✅ |
| 32 | 4-column table cannot broadcast | `RuntimeError … a (8) … b (4) at non-singleton dimension 3` (verbatim) | ✅ |
| 34 | `9.537e-07` spread ⇒ use `allclose`, not `==` | `==` rejects the diagonal: `False` | ✅ |
| 37 | two bounds checks are not interchangeable; explicit path must use `.max()` | `position_ids=[[0,1,2,3,20]]` → `ValueError: position 20 needs 21 rows, but max_seq_len is 16` while a `positions[-1]`-only check would pass (`last=4`) | ✅ |
| 39 | tables are not in the `state_dict`; different `theta` ⇒ different attention | `rope state_dict: []`; `cos rows equal: False` | ✅ |
| 41 | last position is `start_pos + T − 1` (error says `18` for `start_pos=14`) | `ValueError: position 18 needs 19 rows, but max_seq_len is 16` (printed) | ✅ |
| 47 | `.repeat` tiles (same shape, wrong pairing) and the model still runs | `repeat_interleave`: `[[0,1],[0,1],[6,7],[6,7]]`; `.repeat`: `[[0,1],[6,7],[0,1],[6,7]]`; shapes agree → `True` | ✅ |
| 49 | divisibility guard rejects the swapped pair before any layer is built | `ValueError: num_heads (2) must be divisible by num_kv_heads (4)` | ✅ |
| 52 | confusing `head_dim` and `d_model` widths breaks the scale broadcast | `RMSNorm(dim=8)` on `(2,4,5,32)` → `RuntimeError: The size of tensor a (32) must match the size of tensor b (8) at non-singleton dimension 3` | ✅ |
| 55 | double rotation changes keys; re-normalising cached keys changes them once the scale is learned | double rotation changed keys: `True`; learned-scale re-normalisation max diff `2.2604` (unit scale is idempotent — see A4) | ✅ |
| 59 | "stabilize" ≠ "shrink": QK-Norm **raised** the score spread here | printed `1.0239` vs `0.3082`, `2.3407` vs `1.0761`, `0.5367 → 0.999998` | ✅ |
| 61 | a single cached token sees an all-visible mask; wrong `start_pos`/`layer_idx` is silently wrong | `triu(ones(5,5),1)[-1:]` has `any masked: False`; `forgetting start_pos breaks the match: True` (printed) | ✅ |

Practice blocks also replay byte-exactly: cell 14 (`[1.0, 1.0, 1.0, 1.0]` / `[1.0, 2.0, 3.0, 4.0]` / `1.0`), cell 27 (`18432` / `32768` / `0.5625`), cell 44 (`(1, 1, 8, 4)` / `[0.2837, 1.0, 0.2837, 1.0]`), cell 64 (`4` / `(1, 3, 16)` / `648`), cell 70 A (`57` / `58,368` / `116,736` / `58,368`), cell 70 B (`4096` / `8192` / `448.0` / `896.0`).

---

## 4. Ten-point rubric

| # | Check | Verdict | Evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → `PASS … (kernel=llm-reasoning-lab, code=28, cells=71)`; file loaded, re-executed and re-serialised twice by `nb_tool`. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s when required | **PASS** | 6.4 s reported / 7.56 s wall (repeat 6.2 s), 0 tracebacks, 28/28 executed, exit 0. `requires_fast_demo: false`, so no FAST_DEMO obligation; still finishes in ~1/10 of the budget. Two runs produce identical stdout (deterministic). |
| 3 | All `required_lessons` present, full depth, no stubs, no >40-line undigested wall | **PASS** | `## 6.16` cell 2, `## 6.17` cell 15, `## 6.18` cell 28, `## 6.19` cell 45. Per-lesson md words **1645 / 1523 / 2193 / 3195** (tail richest, no truncation); code cells per lesson **5 / 5 / 7 / 10** (one starter each). `stub_markers: []`. Longest code cells: cell 54 = 40 non-blank lines, cell 36 = 38, cell 58 = 36 — at, not over, the ceiling, each digested line-by-line in cells 55/37/59. |
| 4 | Every `owned_gap_api` micro-taught before production use; every `referenced_gap_api` reminder + resolving link | **PASS** | `RMSNorm` md 5 → code 6 `(2,3,6)` → walk 7; `SwiGLU` md 20 → code 21 `(2,5,8)` → walk 22; `RoPE` md 35 → code 36 → toy `(1,2,4,8)` 38 → walk 39; `QK-Norm` md 50 → toy `(2,4,5,4)` 51 → walk 52; `GQA` md 53 → code 54 → walk 55; `repeat_interleave` md 45 → toy 46 `(1,2,3,2)→(1,4,3,2)` → walk 47, all before production use at 54; `torch.cos`/`torch.sin` md 28 → toy 29 → walk 30 ("Reading the trig micro-lesson") before the table cell 31. Referenced `nn.Linear` (cells 0, 20, 53) and `.contiguous` (cells 0, 53) carry reminders + relative links that resolve. |
| 5 | Accurate walkthroughs; claims about executed behaviour/output match stdout; reproducing gotchas | **PASS** | All five previously-failing claims now reproduce verbatim (§2) and **all 20 gotchas** re-execute as written (§3). 8+ quoted numbers re-derived: `mean 1.6667`, `variance 13.1389`, `rms 3.989570`, mean-square `15.9167` (= `13.1389 + 1.6667²`), `57` norm layers, `9,437,184` vs `12,582,912`, inv_freq ladder, `cos_table row 1`, Toeplitz diagonals, `768/1024/0.75`, `3072/16/3088/4096`, `1.043e-07`, `0.000e+00`, `648`, `448.0/896.0` MiB. Every `run` count “offset 0 / offset 2” statement now matches the fence above it. |
| 6 | Key Takeaway + Micro-Exercise + empty starter + `<details>` solution per lesson | **PASS** | `### Key takeaway` + `### Try it yourself` at cells 12, 25, 42, 62; exactly 4 starters (`# Your code here`, cells 13, 26, 43, 63, unexecuted); `<details>` at 14, 27, 44, 64 + Book exercises at 70. `stats`: `details_blocks: 5`, `starter_code_cells: 4`. |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX, links | **PASS** | Notebook prose vs `b2` PDF 361–377: **0 shared 8-, 10-, 12- and 16-grams**; only 4 shared 6-grams, all API idioms / the standard expansion "a gated linear unit (GLU)". Diagrams: cell 2 (RMSNorm flow), 15 (GPT-2 vs SwiGLU), 28 (split-halves layout + q/k→scores flow), 45 (MHA vs GQA) — 5 diagrams, ≥ 1 per lesson. LaTeX delimiters balanced in all 43 md cells (`$$` and inline `$` parity). Links: 13 relative occurrences, 12 resolve; the single miss is the wrap-up forward pointer (§ A1). |
| 8 | Artifact I/O via `get_artifacts_dir()`, device via `get_device()`, FAST_DEMO rules | **PASS** | Arithmetic-only page: no dataset/weight/artifact I/O, so `get_artifacts_dir()` is legitimately not needed. Cell 1: `set_seed(123)`, `DEVICE = get_device()`, prints `torch: 2.15.0+cpu` / `device: cpu`. `requires_fast_demo: false` → no `FAST_DEMO` switch required; `demo_config` (tiny) is printed next to the faithful `qwen3_06b` config, which matches `QWEN_CONFIG_06_B` (b2 PDF 376 = printed 351) field for field. No `.cuda()`, no network/`hf_hub_download`/`from_pretrained`, no `sys.path`/`os.chdir`, no bare `except:`; every `torch.randn` is preceded by `manual_seed`. |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, match inline | **PASS** | Signatures match `INTERFACES.md` §`book2/qwen3_layers.py` exactly: `RMSNorm(dim, eps=1e-6)`; `RotaryPositionalEmbedding(head_dim, max_seq_len, theta=1_000_000.0)` with `forward(x, position_ids=None, start_pos=0)`; `SwiGLU(dim, hidden_dim=None, dropout=0.0)`; `GroupedQueryAttention(d_model, num_heads, num_kv_heads, head_dim, max_seq_len, rope_theta, qk_norm, dropout)` with `forward(..., kv_cache=None, layer_idx=0)`; `(B,T,d_model)→(B,T,d_model)`; RoPE `(B,H,T,D)`; `repeat_interleave` expansion; per-head QK-Norm. ruff clean, 43/43 pytest. Wrap-up cells 66/68 assert equality; module is the inline logic plus validation/docstrings. Test file covers shapes, dtype preservation, determinism, gradient reach, causal masking, KV-cache equivalence, manual-reference attention math and every ValueError path. |
| 10 | `books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11/12 (all predate the author windows); `AGENTS.md` 12-12 13:22, `INTERFACES.md` 12-12 22:17, `book2/__init__.py` 12-12 17:30. Only the three `owned_files` were written inside the author windows — module `04:57:46`, test `04:58:09` (author-1 window 04:54→05:09), and the notebook alone in the fix window (outputs refreshed again by this QA). `artifacts/tmp/m06_05_qwen3_primitives/` does not exist. No notebook prose/code, `src/`, `tests/` or governance edits by QA. |

---

## 5. PDF fidelity spot-check (`b2` PDF 361–377 = printed 336–352)

| Page (PDF) | Book content | Notebook |
| ---: | :--- | :--- |
| 361–363 | Appendix C intro, Fig. C.1 GPT-2 vs Qwen3, **C.1 RMSNorm** (no centering ⇒ not zero-mean) | cell 0/2 — module M6, printed/PDF page ranges exact; centering distinction taught |
| 363–368 | **C.2 feed-forward / SwiGLU**, SiLU vs GELU vs ReLU kink, the `9,437,184` vs `12,582,912` arithmetic | cells 15–24 — same activation comparison and the **identical** parameter totals |
| 368–370 | **C.3 RoPE**, explicitly the *split-halves* pairing vs interleaved | cells 28–44 — split-halves stated, `[x0…x3 | x4…x7]` pairing, `[-x2, x1]` rotation |
| 370–373 | **C.4 GQA + QK-Norm**, `repeat_interleave(group_size, dim=1)`, KV cache | cells 45–61 — head sharing, `repeat_interleave`, per-head RMSNorm, cached path |
| 376–377 | Listing C.7 `QWEN_CONFIG_06_B` (151,936 / 40,960 / 1024 / 16 / 28 / 3072 / 128 / 8 / 1e6 / bf16) | cell 1 `qwen3_06b` — field-for-field identical |

C.5/C.6 (transformer block, main model code) are out of scope here and belong to `m06_06_qwen3_model`, which the wrap-up correctly hands off to. Prose is freshly written throughout; the book's listings, captions and diagrams are not reproduced.

---

## 6. Advisories (non-blocking — no rubric point fails)

- **A1 — forward link.** Cell 70 links `m06_06_qwen3_model.ipynb`; the target is not authored yet (`m06_06_qwen3_model` is `queued`). Repo-wide this is the established convention for next-notebook pointers (cf. m06_04 review A3). All prerequisites (`m06_01`, `m06_04`, `m02_03`, `05_neural_networks`, `m02_02`) and every `referenced_gap_apis` link resolve.
- **A2 — cell 11 wording.** Measured: `RMSNorm.state_dict()` → `['scale']`, course `LayerNorm` → `['scale', 'shift']`; cross-loading raises `RuntimeError: Unexpected key(s) in state_dict: "shift"` (so "cannot be loaded" reproduces). Locally the `scale` name and width are *identical*, so "every normalization tensor changes name and width" only holds across GPT-2 vs Qwen3 model sizes. Not contradicted by any stdout; reword only if the cell is ever touched.
- **A3 — cell 54 size.** Exactly 40 non-blank lines (hard ceiling) and cell 58 is 36; both are digested in cells 55/59. No action, but do not grow them.
- **A4 — cell 55 counterfactual.** Not executed in-cell. Re-tested: double rotation changes the tensors (`True`); re-normalising already-normalised keys changes them only once the learned scale is non-uniform (unit scale is idempotent, `0.0000`; learned scale max diff `2.2604`). The claim is about a reordering in a trained model, so it holds; quoting a measured number would make it airtight.
- **A5 — cell 4 self-demonstration.** The corrected `x + eps` gotcha is true and reproduces, but the cell above (3) only runs the correct `rsqrt(mean + eps)` path. Two extra lines in cell 3 (`plus = zero_row + eps; print(plus / plus.pow(2).mean().sqrt())`) would make the gotcha self-evidencing per `STYLE_GUIDE.md` §4.
- **A6 — two loose cell references.** Cell 19 says "the activation table in the previous cell" (the table is cell 16, its walkthrough is cell 17 — two cells earlier); cell 37 says "the ladder from the previous cell" (built in cell 31/32). Content of both statements is correct; only the citations are loose. Prose citations are advisory under rubric 5.
- **A7 — executor stream split.** Cells 31, 33, 46, 51 are stored as several stdout stream messages (some split mid-line); display concatenation is correct and `validate` passes. Purely cosmetic.

---

## 7. VERDICT

**VERDICT: PASS** — 10/10 rubric points.

Attempt 2 fixes all four blocking rubric-5 defects plus the stale cell-30 reference: the `x + eps` claim now describes the measured constant-`1.0` row, the four-column-table claim quotes the real `RuntimeError`, the swapped-head-count claim quotes the real `ValueError`, and the Toeplitz walkthrough quotes the three diagonals value for value. Beyond the five fixes, all 20 gotchas and 6 solution/exercise blocks re-execute exactly as written; the notebook runs offline on CPU in 6.4 s with identical output across runs; the promoted module and test match `INTERFACES.md` (ruff clean, 43/43 pytest, bit-for-bit agreement with the inline classes); and ownership shows no writes outside `owned_files`.

Transitioned to `ready_to_integrate`. Runtime note: notebook execute **6.4 s** reported / **7.56 s** wall; this QA audit took ~8 minutes of agent time.

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 06_transformers\m06_05_qwen3_primitives.ipynb (kernel=llm-reasoning-lab, code=28, cells=71)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 28/28 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0, 20 and 53 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 13/13 relative links resolve |
| Rewritten link labels | **PASS** — `05_neural_networks` -> **1.3 Loss, gradients, and the first learning step**; three `nn.Linear` links now point to M1.1. Heading verified verbatim |
| Referenced gap APIs | **PASS** — `nn.Linear` (owner `m01_01_neuron_classification`, §1.3 named in cell 0) has reminders + resolving owner links; non-M0 `.contiguous` (owner `m06_01_self_attention`) link preserved |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0, 20 and 53 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

