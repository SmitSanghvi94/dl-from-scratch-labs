# QA Review — `m05_01_rnn_sequences` (M5.1 Recurrent Networks for Sequences)

- **Task:** `m05_01_rnn_sequences` · module **M5** · book `dl` · **PDF pages 309–328** (printed **279–298**)
- **Notebook:** `05_sequences/m05_01_rnn_sequences.ipynb` — 73 cells (48 Markdown / 25 code), kernel `llm-reasoning-lab`, nbformat 4.5
- **Round:** **attempt 4** — fresh independent QA after the **second Debugger pass** (`dbg-m05-01-2`) and the author recheck (`author-recheck-m05-01`).
- **QA reviewer:** `qa-m05-01-final2` — did not write the notebook, did not take part in rounds 1–3. Claim `2026-12-12T14:47:19Z`; freshness holds (`author_history[-1] = author-recheck-m05-01 ≠ qa-m05-01-final2`).
- **Scope:** all 10 rubric points; **every** one of the 20 `> **Watch out:**` claims and every count/index/width claim re-executed in fresh processes; all 20 walkthrough output blocks diffed against fresh stdout; all 5 `<details>` solutions executed verbatim; `FAST_DEMO = False` exercised end-to-end; the PDF slice re-read for fidelity and n-gram originality.
- **Write scopes used:** refreshed notebook outputs (`nb_tool.py execute`) + this report. No notebook prose/code, `src/`, `tests/`, `books/`, `PROGRESS.md`, or governance edits. No git. Scratch under `artifacts/tmp/m05_01_rnn_sequences/` was created for measurement and **deleted** (§8).

---

## 1. Measured runtime, validate, stats, mechanical battery

| Check | Command | Result |
| :--- | :--- | :--- |
| Execution | `uv run python scripts/nb_tool.py execute 05_sequences/m05_01_rnn_sequences.ipynb --device cpu --timeout 60` | `EXECUTED … in 9.8s (device=cpu, timeout/cell=60s)`, exit 0, wall clock **11.02 s** |
| Validation | `uv run python scripts/nb_tool.py validate … --require-executed` | `PASS (kernel=llm-reasoning-lab, code=25, cells=73)` |
| Independent replay | fresh process, all 21 non-starter code cells `exec`'d in order, stdout compared with stored outputs | **21/21 byte-identical** |
| Walkthrough blocks | 20 fenced ```text stdout blocks vs the corresponding code cell's stored stdout | **20/20 EXACT**, 0 mismatches |
| Solutions | all 5 `<details>` Python snippets executed verbatim (cell 72's two-space `h_n:` gap is cosmetic) | **5/5** match "Expected output" |
| Gotcha / count ledger | 80+ assertions over all 20 watch-outs and every count/index/width claim (§6) | **all PASS** (3 initial harness bugs were mine, corrected and re-measured — §6 note) |
| Execution state | all 25 code cells `execution_count` 1…25, **no error outputs**, no unexecuted cells | clean |

Budget: **9.8 s ≪ 60 s**. `requires_fast_demo` is `false` for this task, and the notebook still ships `FAST_DEMO = True` and stays far inside the floor. `LLM_LAB_DEVICE=cpu` honoured; cell 1 prints `torch: 2.15.0+cpu` / `device: cpu`.

`stats --json` (after this execution):

```json
{
  "total_cells": 73,
  "markdown_cells": 48,
  "code_cells": 25,
  "markdown_words": 13076,
  "avg_words_nontrivial_markdown": 272.4,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 25,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "05_sequences\\m05_01_rnn_sequences.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

### Depth floors (`STYLE_GUIDE.md` §5), measured per lesson

| Lesson | cells | Markdown words | non-starter code cells | `> **Watch out:**` | `<details>` | starter | ASCII |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| 5.1 Recurrence | 2–17 | 2729 | 4 (4, 7, 10, 13) | 4 | 1 | cell 16 | 1 |
| 5.2 BPTT | 18–34 | 3207 | 6 (20, 22, 24, 26, 28, 30) | 6 | 1 | cell 33 | 1 |
| 5.3 Padding | 35–47 | 1932 | 3 (37, 40, 43) | 3 | 1 | cell 46 | 1 |
| 5.4 Forecasting | 48–71 | 3960 | 7 (50, 52, 55, 58, 61, 64, 67) | 7 | 1 | cell 70 | 1 |
| Wrap-up | 72 | 713 | 0 | 0 | 1 (exercise) | – | 0 |

ASCII diagrams on shape/flow change: **4** (cell 2 rolled-vs-unrolled, cell 18 forward/backward BPTT, cell 35 padding + mask, cell 48 CSV→window→RNN→head). Stub markers: **none**. Unbalanced `$` cells: **none**. Longest code cell **35 lines** (cell 28) — over the 5–25 target, under the **40-line hard ceiling**; cells 50 (34), 1 (29), 52 (29), 67 (28), 30 (26) also above target (see §7).

---

## 2. Final retry / second-Debugger fixes verified (fresh measurements)

The previous round (attempt 3) FAILed rubric 5 on three measured inaccuracies. The second Debugger (`dbg-m05-01-2`) changed **one code cell (28: one added print line, 33 → 35 lines)** and rewrote three prose passages (cell 29 ¶2, cell 29 watch-out, cell 51 watch-out). **All three are now accurate; verified by fresh execution, not by reading the diff:**

| # | Previous defect (§8 of the attempt-3 report) | Current text | Fresh measurement | Verdict |
| ---: | :--- | :--- | :--- | :--- |
| 1 | Cell 29 ¶2 called the printed difference `5.012101650238037` "two different gradients summed together, a number with no meaning as either one". | ¶2 now: the buffer "ends up holding both gradients together — measured `10.024203300476074`, exactly twice the `5.012101650238037` on the line above"; "What the next line prints is therefore not a comparison of the two methods at all: subtracting the copy leaves the manual gradient, whose largest entry is `5.012101650238037`". | `.grad` after the second backward = **`10.024203300476074`** = exactly `2 × 5.012101650238037` (`==` → True). Printed reused-buffer difference = **`5.012101650238037`** = independently measured `max|g_manual|` = `5.012101650238037`. The sum is **not** the printed number. ¶4 ("the maximum absolute entry of the manual gradient, which is also what the reused-buffer difference above printed") agrees with ¶2 — **no contradiction**. | **FIXED** |
| 2 | Cell 29 watch-out claimed "the difference would then be measured against a buffer of zeros" — non-reproducing. | Clause deleted. Watch-out now states only measured facts: the alias survives the default `zero_grad()` "by luck" at `5.012101650238037`; `zero_grad(set_to_none=False)` "zeroes that same tensor in place — measured `0.0` — so what a stale reference keeps depends on which clearing mode ran"; the clone removes that dependence. | Alias `is` `.grad` → True. Default `zero_grad()` → `.grad is None` True, alias keeps **`5.012101650238037`**. `set_to_none=False` → alias wiped **in place** to **`0.0`** (`alias is .grad` still True). The old counterfactual, re-run, is factually different: with a plain alias + **either** clearing mode the next backward refills the same tensor, so the difference is **`0.0`** and `allclose` is **vacuously True** (`x − x`) — exactly why the clause had to go. The surviving halves reproduce byte-for-byte. | **FIXED** |
| 3 | Cell 51 watch-out claimed "the only code that touches `weather` is the writer guarded by `if FAST_DEMO:` in the next cell" — false (cell 50 assigns and prints it). | Watch-out now: "`weather` is assigned only once, in the cell above, as `None` when `FAST_DEMO` is `False`; every later read of it is either that cell's `None`-safe print or a read inside the `if FAST_DEMO:` block of the next cell, and the only code that writes the table to disk is that guarded block." | Full identifier audit of code cells 50/52: **one assignment** (cell 50 line 30, `… if FAST_DEMO else None`); **one `None`-safe read** (cell 50 line 32); **two reads inside `if FAST_DEMO:`** (cell 52 lines 2 and 6, the `else:` starts at line 9); the only CSV writes are that guarded block. `FAST_DEMO=False` probe: `weather is None` → **True**, prints `synthetic table: None`. | **FIXED** |

Regression sweep: independent replay of all 21 non-starter cells is byte-identical to the stored outputs, so the cell-28/29 rewrite did not disturb any earlier walkthrough. Cell 29's fenced block equals cell 28's 7-line stdout **exactly**; cell 28's alias block is still the final **8** code lines and contains exactly **3** print calls (the prose's "last eight lines" / "last three printed lines" measured 8 and 3).

---

## 3. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `nbformat 4.5`; `kernelspec {'display_name': 'Python (llm-reasoning-lab)', 'language': 'python', 'name': 'llm-reasoning-lab'}`; 73 cells / 48 Markdown / 25 code; `validate --require-executed` PASS; all code cells executed 1…25, zero error outputs. |
| 2 | Clean top-to-bottom CPU execution, 0 tracebacks, < 60 s | **PASS** | **9.8 s**, exit 0, `tracebacks: 0`; the two deliberate exceptions (cell 26) are caught with `except RuntimeError` (never bare); fresh replay of all 21 non-starter cells reproduces every stored byte. |
| 3 | All `required_lessons` present, full depth, no rushed tail, no stubs, no >40-line wall | **PASS** | Headings exactly at cells **2 / 18 / 35 / 48** (`## 5.1`…`## 5.4`); the tail lesson 5.4 is the deepest (3960 words, 7 code cells: fixture → loader → windows → split → normalise/benchmark → model → training → plots). `stub_markers: []`; longest cell **35** lines < 40; 4 lessons × ≥2 Markdown→Code→Markdown cycles (4/6/3/7 code cells). |
| 4 | Every `owned_gap_apis` JIT micro-lesson before production use; every `referenced_gap_apis` reminder + working link | **PASS** | `nn.RNN`: cells **6 (md) → 7 (toy `(2,2,3)`→`(2,2,4)`, four tensors, 36 params) → 8**, before the first chapter-scale use (cell 10). `backpropagation through time`: **19 → 20** (scalar `float64`, 6 steps) **→ 21**, before cell 28. `sequence padding`: **36 → 37** (lengths `[5,3,6,2]`, mask) **→ 38**, before cell 40. Referenced: `nn.Linear` reminder at cell 0 + cell 60 with `../01_learning/m01_01_neuron_classification.ipynb` (**exists**); `.backward` reminder at cell 0 + cell 18 with `../part0_pytorch_foundations/04_autograd.ipynb` (**exists**). |
| 5 | Every non-starter code cell followed by an accurate line-by-line walkthrough whose cited shapes/numbers match stdout, with a concrete gotcha | **PASS** | 20 code→walkthrough pairs (4→5, 7→8, 10→11, 13→14, 20→21, 22→23, 24→25, 26→27, 28→29, 30→31, 37→38, 40→41, 43→44, 50→51, 52→53, 55→56, 58→59, 61→62, 64→65, 67→68): **all 20 fenced blocks match fresh stdout EXACTLY**; 20/20 have a concrete `> **Watch out:**`; every one of the 20 watch-out claims re-executed (§6) — including the three that failed in attempts 2–3 (§2). |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + `<details>` solution | **PASS** | 5.1: cells 15 / 16 / 17 · 5.2: 32 / 33 / 34 · 5.3: 45 / 46 / 47 · 5.4: 69 / 70 / 71. `details_blocks: 5` (4 lesson solutions + wrap-up exercise), `starter_code_cells: 4`, starters are one-line comment stubs with no outputs. |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX, faithful to the slice | **PASS** | vs pp. 309–328: **0 shared alphabetic 8-grams, 0 at 10-grams, 0 at 12-grams** in prose (fenced blocks stripped); longest shared contiguous run **7 tokens** (`average of the current input and the`) — a generic technical phrase inside freshly worded prose. The only shared 8-gram in the full Markdown is the fixture's own column-name list (`p mbar t degc tpot k tdew degc`, i.e. data). LaTeX: no unbalanced `$`/`$$` cell. Fidelity spot-checks against the slice: p. 313 Listing 7-3 `pd.read_csv(…, index_col=0)` ✓; p. 315 Listing 7-5 `past_seq = 2 * daily_samples`, `lag = 72`, `temp_idx = 1`, stride `= daily_samples` (full-mode `stride: 144`) ✓; p. 316 `batch_size=32` ✓; p. 317 commonsense benchmark = same clock time one day earlier ✓; p. 318 Listing 7-12 `hidden_size=2` ✓; p. 319 `epochs = 100`, `lr=0.001` ✓. The book's own `2.67 °C / 0.32` are **not** borrowed — the notebook reports its own fixture values (`0.7703 °C / 0.1513`). |
| 8 | Artifact I/O uses `get_artifacts_dir()`; device via `get_device()`; `FAST_DEMO = True` + faithful `else:` | **PASS** | Artifact I/O only via `get_artifacts_dir("fixtures/m05_rnn")` (cell 1 `DATA_DIR`, cell 50 `fixture_path`) and `get_artifacts_dir("datasets/jena_climate")` (cell 52 `else:`). No absolute paths, `sys.path`, `os.chdir`, `.cuda()`, URLs, or network imports. `set_seed(123)` cells 1 / 61 / 64; `DEVICE = get_device()` cell 1; `.to(DEVICE)` cell 61. Every `torch.randn`/`randperm` is seeded (cells 10 / 28 / 30 / 55 / 64). **`FAST_DEMO = False` measured end-to-end** (§4). |
| 9 | Strict file ownership; promoted module/test (if any) match `INTERFACES.md`, ruff + pytest, inline-vs-module cell | **PASS (N/A module)** | `promoted_module: null`, `test_file: null`; `INTERFACES.md`: M1–M5 notebooks promote nothing → no ruff/pytest and no wrap-up module cell. Ownership: `05_sequences/` contains **only** `m05_01_rnn_sequences.ipynb`; recent mtimes belong to this task's notebook or to concurrent other-task files (`02_training/m02_03…`, `m02_04…`, `03_vision/m03_02…`, `src/…/book1/schedules.py`, `tests/book1/test_schedules.py`) — none is a governance file and none is outside this task's ownership. |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `dl` PDF mtime **2026-12-12 13:13:14**, `b1`/`b2` **2026-12-11 19:12:21/22** — all before the author/debugger/QA window (author recheck 20:11:43–20:14:55 local). Governance untouched: `AGENTS.md` 13:22:02, `STYLE_GUIDE.md` 16:34:15, `INTERFACES.md` 13:23:29, `CURRICULUM.md` 13:21:24, `pyproject.toml`/`uv.lock` 13:22:06, `scripts/nb_tool.py` 13:34:52, `scripts/task_ctl.py` 13:21:40, `src/from_scratch_lib/common.py` / `tests/test_common.py` 2026-12-11 19:25:13. `artifacts/tmp/m05_01_rnn_sequences/` was **deleted** after measurement (§8). The only persistent artifact is the reusable fixture `artifacts/fixtures/m05_rnn/jena_fixture_hourly.csv`, not scratch. |

**Score: 10/10 PASS.**

---

## 4. Exact stdout citations re-measured (cell-indexed)

Every value below came from this reviewer's own execution (fresh replay + targeted re-runs) and matches the notebook text:

| Cell | Measured stdout (verbatim) |
| ---: | :--- |
| 1 | `torch: 2.15.0+cpu` · `device: cpu` · config `{'daily_samples': 24, 'days': 48, …, 'hidden': 8, 'epochs': 24, 'batch_size': 8, 'lr': 0.01}` |
| 4 | `steps: 20` · `comb filter: ['0.00', … '1.00', '0.50', '0.25', '0.12', …]` · `first output above 0.5 at step: 5` (comb[11] = `1 - 0.5**8` = `0.99609375` → `1.00`; comb[12] = `0.498046875` → `0.50`) |
| 7 | `trainable parameters: 36` (12+16+4+4) · `final state equals the last output: True`; manual `tanh(x @ W_ih.T + b_ih + carried @ W_hh.T + b_hh)` matches `nn.RNN` to `5.960e-08` |
| 10 | `largest difference: 5.960464477539063e-08` (= exactly `2**-24`) · `parameters at T=5: 36` / `at T=500: 36` · `torch.equal(replayed, full_output)` → `False` · cat(dim=0) → `(10, 1, 4)` |
| 13 | `change at step 2 -> per-step change: [0.0, 0.0, 0.223979, 0.181411, 0.067363]` · `change at step 0 -> …: [0.241632, 0.192149, 0.080097, 0.037013, 0.014576]` · `steps untouched by the step-2 change: 2` (exact `0.0`s) |
| 20 | `input steps: 6` · `final state: 0.476305` · `weight.grad after one .backward(): 0.6627836295606918` (prose: feeding the rounded `0.476305` back gives `0.6627832507982052` → gap `3.8e-07`, i.e. it does not reproduce) |
| 22 | `autograd gradient: 0.6627836295606918` · `hand BPTT gradient: 0.6627836295606918` · `finite difference: 0.6627836295625134` (gap `1.82e-12`, eleven matching decimals) · `autograd == hand BPTT: True` · contributions `['+0.273340', '+0.317610', '+0.079156', '-0.037880', '+0.030558', '+0.000000']`; oldest contribution exactly `0.0`; a mis-ordered loop gives `0.5965052666046227` (tripwire real) |
| 24 | `truncated every 2 steps: 0.5909500109147224` (== sum of newest 2) · `truncated every 3 steps: 0.6701059240975406` (== newest 3) · `every=0` == full; `every=2` == `every=4` |
| 26 | `gradient after another pass, no zeroing: 0.7513103718635905` = `2 × 0.37565518593179525` → `True` · `a second .backward() … raises:` `Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed)`; `retain_graph=True` is a working fix (measured) |
| 28 | `difference while the .grad buffer is reused: 5.012101650238037` · **`the .grad buffer now holds both gradients added together: 10.024203300476074`** · `difference after zero_grad(): 4.76837158203125e-07` (= exactly `8.0 × 2**-24`) · `allclose: True` · `plain assignment aliases .grad: True` · `after default zero_grad(): .grad is None: True \| alias still holds: 5.012101650238037` · `after zero_grad(set_to_none=False): alias holds: 0.0` |
| 30 | `T=  2  → 8.038e-01` … `T= 64  → 7.783e-19` · `log10 drop per doubling: ['2->8: -0.71', '8->16: -2.75', '16->32: -4.40', '32->64: -9.45']` · `total log10 drop T=2..64: -18.01 over 5 doublings -> -3.60 per doubling` (recomputed from `reach`; `round(log2(b/a))` = `[2,1,1,1]`) |
| 37 | `lengths: [5, 3, 6, 2]  longest: 6` · `real entries: 16  invented entries: 8` (5+3+6+2 = 16; 4×6−16 = 8) · `row 1 padded: [0.10000000149011612, 0.20000000298023224, 0.30000001192092896, 0.0, 0.0, 0.0]` |
| 40 | `largest difference: 0.14808234572410583` · `output at the last real step: [0.180369, -0.807746, 0.394316, -0.664885]` · `gathered state matches the unpadded h_n: True` |
| 43 | `batch: (3, 6, 1)  out: (3, 6, 4)  h_n: (1, 3, 4)` · `gathered last states: (3, 4)  lengths: [6, 3, 4]` · `h_n is the state after the padded width, not per-row: True` (`state[0,2] == out[2,5]`) |
| 50 | `measurement columns: 14` · `synthetic table: ((1152, 14), dtype('float64'))` (24×48 = 1152) · `past window (hours): 48  forecast lag (hours): 12` |
| 52 | `wrote jena_fixture_hourly.csv on disk: 146604 bytes` · `dataframe rows: 1152  columns: 14` · `data array: (1152, 14) float64` · `first two rows, temperature column: [3.0007, 3.4477]`; without `index_col=0`: `(1152, 15)` `object`, header starts `'Date Time'`, `data[0,1] = 1013.0262`, and `np.mean` of that object array raises exactly `TypeError: can only concatenate str (not "float") to str` |
| 55 | `windows: (182, 48, 14)  targets: (182, 1)` · `train windows: (145, 48, 14)  validation windows: (37, 48, 14)` · `last training window index: 144  first validation window index: 145` · `late windows a shuffled split would move into training: 30` (30/37 = 81 %) |
| 58 | `target mean: 10.0623  target std: 5.0927` · `benchmark in Celsius: 0.7703` · `benchmark in normalised units: 0.1513` (0.7703/5.0927 = 0.15126; `0.72/0.1513 = 4.76` → "nearly five times") · `compared pairs: 182  == windows: 182` |
| 61 | `RNN parameters: 192  head parameters: 9` (8·14+8·8+8+8 = 192; 8+1 = 9; total 201) |
| 64 | `epochs: 24  best val MAE: 0.12034781277179718`; printed epochs 0/4/8/12/16/20/23 = 0.3964/0.1847/0.1601/0.1449/0.1383/0.1325/0.1530 (train) and 0.2198/0.1590/0.1644/0.1358/0.1277/0.1387/0.1480 (val); epoch 23 train 0.1530 > val 0.1480; val non-monotone (epoch 8 0.1644 > epoch 4 0.1590) |
| 67 | `best epoch: 21  best val MAE: 0.1203` · `epochs under the benchmark: 15  first one: 7` · `final val MAE: 0.148  benchmark: 0.1513` · `final model beats the benchmark: True` · `mean forecast error on validation (degC): 0.7537` · `largest forecast error on validation (degC): 2.3581` (margin 0.0033; 0.7537/5.0927 = 0.1480 → "roughly 0.15") |
| 17 / 34 / 47 / 71 / 72 | solutions re-run: `largest difference: 0.0` · `full: 0.6627836295606918` / `every 4: 0.5909500109147224` · `gathered: [[-0.048632, 0.339907], [0.246709, 0.601303], [0.418242, 0.661354]]` + `row 0 matches unpadded: True` · `mean absolute error: 0.7702967032967034` / `median absolute error: 0.6626500000000002` · `parameters: 336` `out: (3, 10, 8)  h_n: (2, 3, 8)` `weight_ih_l1: (8, 8)` (192 + 144 = 336) |

All 60+ quoted numbers/shapes reproduce; the 4 ASCII diagrams contain no numeric claims.

### `FAST_DEMO = False` probe (rubric 8 evidence)

Cells 1/50/52 re-executed with `FAST_DEMO = False` in a fresh process, artifacts root redirected to a temp directory (patched `get_artifacts_dir`; repo artifacts untouched):

```text
config: {'daily_samples': 144, 'past_days': 2, 'lag': 72, 'stride': 144, 'hidden': 2, 'epochs': 100, 'batch_size': 32, 'lr': 0.001}
cell 50: measurement columns: 14 / synthetic table: None / past window (hours): 288  forecast lag (hours): 72
         weather is None: True
cell 52: FileNotFoundError: FAST_DEMO is False and the real record is missing; expected it at
         …\datasets\jena_climate\jena_climate_2009_2016.csv. Download jena_climate_2009_2016.csv … The synthetic
         fixture at …\fixtures\m05_rnn\jena_fixture_hourly.csv is deliberately kept under a different name and is
         not a substitute.
```

With a real-format 3 024-row record (14 columns, `Date Time` + ten-minute stamps) placed at that exact path, the whole branch runs clean and the synthetic fixture is **never written**:

```text
cell 52: reading the real record on disk: 384072 bytes / dataframe rows: 3024  columns: 14 / data array: (3024, 14) float64
cell 55: windows: (19, 288, 14)  targets: (19, 1)   train 15 / validation 4
cell 58: target mean: 16.9506  target std: 1.4966 / benchmark in Celsius: 1.8279 / normalised: 1.2214
cell 61: RNN parameters: 36  head parameters: 3          (hidden=2: 2·14+2·2+2+2 = 36; 2·1+1 = 3)
cell 64: epochs: 100  best val MAE: 0.3307882845401764   (100 epochs, as the book's Listing 7-13)
cell 67: final val MAE: 0.3308  benchmark: 1.2214  final model beats the benchmark: True
```

(`VPdef` in a first, degenerate synthetic record was constant, so `feature_std` was 0 and the normalisation produced NaN; that was a defect of the fabricated record, not of the notebook — the record used above varies in all fourteen columns and the branch trains to a finite loss. `daily_samples=144` × `past_days=2` = 288-step windows, `lag=72`, stride 144, `hidden=2`, `epochs=100`, `batch_size=32`, `lr=0.001` all match pp. 315–319.)

---

## 5. Structural / ownership evidence (rubric 3, 4, 6, 9, 10)

- **Required lessons:** all four `##` headings present at cells 2 / 18 / 35 / 48, with the exact manifest titles.
- **Gap APIs:** micro-lessons precede first production use (`nn.RNN` 6→7→8 before cell 10; BPTT 19→20→21 before cell 28; padding 36→37→38 before cell 40); referenced `nn.Linear` (cells 0, 60) and `.backward` (cells 0, 18) both have one-sentence reminders + **working** relative links.
- **Links:** every prerequisite / referenced-API link resolves on disk. The single notebook-level unresolved link is cell 72's forward link `m05_02_lstm_seq2seq.ipynb`, which is the repo-wide convention for not-yet-authored next notebooks — measured: **182 notebook-to-notebook links repo-wide, exactly 4 unresolved, all "next notebook" links** (`m03_02→m03_03`, `m05_01→m05_02`, `m07_02→m07_03`, `m09_03→m09_04`). Non-blocking.
- **Ownership:** `05_sequences/` contains only this notebook; governance files, `src/from_scratch_lib/common.py`, `tests/test_common.py`, `scripts/` and `books/` all pre-date the author/debugger/QA window. No notebook source was edited by QA — only outputs refreshed by `nb_tool.py execute` (replay proves the stored outputs are exactly what the code produces).
- **Scratch:** `artifacts/tmp/m05_01_rnn_sequences/` (created by this review for the replay/gotcha/PDF probes) was deleted; `artifacts/tmp/` is otherwise empty of this task's files.

---

## 6. Gotcha / count re-execution ledger (all 20 watch-outs)

All 20 `> **Watch out:**` claims were run — not read. Summary of the 80+ assertions (all PASS):

| Cell | Watch-out claim | Fresh measurement |
| ---: | :--- | :--- |
| 5 | dropping `+ V * echo` makes outputs path-independent | `echo = U*sample` reproduces `no_memory` exactly: every `1` → `0.50`, no past dependence |
| 8 | `h_n` is `(1,2,4)` while `output` is `(2,2,4)`; leading axis is layers, not batch | `h_n[:, -1]` → `(1,4)`; `h_n[0]` == `output[:,-1,:]` (bit-identical); `(2,2,3)→(2,2,4)` |
| 11 | `torch.cat(..., dim=1)`; dim=0 would give `(10,1,4)` | `cat(dim=0)` → `(10,1,4)` exactly; `replayed` → `(2,5,4)`; `==` fails (`torch.equal` False); diff = `2**-24` exactly |
| 14 | zeros must be exact; clone makes the two runs independent | `late_delta[:2]` = `[0.0, 0.0]` exactly, count 2; `early_change`/`late_change` independent storage; lists match stored stdout |
| 21 | re-deriving a gradient from the printed `0.476305` does not reproduce | hand pass seeded with the rounded value → `0.6627832507982052` ≠ `0.6627836295606918` (gap `3.8e-07`) |
| 23 | `delta` recorded before being multiplied; the equality line is the tripwire | contributions sum == grad exactly; a mis-ordered loop → `0.5965052666046227` (tripwire real) |
| 25 | `detach()` placement decides connectivity; `every=0` is falsy → no cut | `every=0` == full; `every=2`/`every=4` equal; cuts equal the newest-2/3 sums exactly |
| 27 | missing zeroing brings the classic silent accumulation bug | `0.7513103718635905` == `2 ×` first pass; a second `.backward()` on one graph raises the quoted message; `retain_graph=True` works |
| 29 | clone reference vs alias, default vs `set_to_none=False` clearing | §2 rows 1–2: sum `10.024203300476074`, printed difference `5.012101650238037` = `max|g_manual|`, after-`zero_grad` `4.76837158203125e-07` (= 8 × `2**-24`), alias survives default clearing at `5.012101650238037`, `set_to_none=False` wipes in place to `0.0`; the removed "buffer of zeros" counterfactual is factually `0.0`/vacuous-True so it stays removed |
| 31 | `T=64` value `7.783e-19` → early steps carry no learning signal | reach column `8.038e-01 / 3.108e-02 / 5.479e-05 / 2.176e-09 / 7.783e-19`; per-doubling `-0.71, -2.75, -4.40, -9.45`; total `-18.01` over 5 doublings → `-3.60` |
| 38 | float32 `0.1` is `0.10000000149011612`, not a padding bug; mask carries the truth | `np.float32(0.1)` = `0.10000000149011612`; 16 real / 8 invented; mask `[T,T,T,F,F,F]` for row 1 |
| 41 | using padded `h_n` is a silent bug; read `output[row, length-1]` | padded vs unpadded `h_n` differ by `0.14808234572410583`; `padded_out[:,2,:]` matches unpadded `h_n` |
| 44 | two index tensors consumed as a pair; derive lengths from the same tensor | rows `[0,1,2]`, last index `[5,2,3]`; result `(3,4)`; row 1 == `out[1,2]`; `h_n[0,2] == out[2,5]` |
| 51 | weather is `None` in full mode; assigned once; writes only in the guarded block | one assignment (`else None`), None-safe print, both cell-52 reads inside `if FAST_DEMO:` (else at line 9), only that block writes; full-mode `weather is None` → True, `synthetic table: None` |
| 53 | `index_col=0` is load-bearing | with it: `(1152,14)` float64, `header[:4]` = p/T/Tpot/Tdew; without: `(1152,15)` object, `'Date Time'` first, `data[0,1] = 1013.0262`, `np.mean` → `TypeError: can only concatenate str (not "float") to str` |
| 56 | slicing by time vs shuffling; print boundary indices | `split=145`, train 145 / val 37, indices 144/145; shuffled split moves 30 late windows into training (81 %) |
| 59 | `0.1513` and `0.7703` are the same fact in two units | benchmark 0.7703 °C = 0.1513 normalised (0.7703/5.0927); `0.72/0.1513 = 4.76` → "nearly five times worse" |
| 62 | head width must equal RNN hidden width; param counts are the arithmetic check | 192 = 8·14+8·8+8+8; 9 = 8+1; both widths from `config["hidden"]`, input from `len(header)` |
| 65 | `best val MAE` is a selection over the validation set, not a held-out score | min over 24 evaluations of the same 37 windows = `0.12034781277179718`; final-epoch value reported separately (0.148) |
| 68 | `best epoch` vs `final val MAE`; curve is not monotone | 21 vs 23; `15` epochs under benchmark, first 7; epoch 8 `0.1644` > epoch 4 `0.1590` |

Note for the record: three of my own harness assertions initially failed and were **my** errors, not the notebook's — (a) I compared `comb[12]` to `0.5` instead of `0.498046875` (which displays as `0.50`), (b) I built the cell-13 RNN without re-applying `set_seed(123)` (so it used a different weight draw), and (c) I compared the mean-gap normalisation to the *best-epoch* loss instead of the final-epoch loss. Each corrected check reproduces the stored output byte-for-byte.

---

## 7. Non-blocking observations (do not require a re-review)

1. Cell 72's forward link `m05_02_lstm_seq2seq.ipynb` does not resolve yet (manifest exists, notebook not authored). Repo-wide convention; measured 4 unresolved of 182 links, all "next notebook".
2. Code cells 28 (35 lines), 50 (34), 1 (29), 52 (29), 67 (28), 30 (26) exceed the 5–25-line target; all are under the 40-line hard ceiling, and the walkthroughs justify the length (cell 28's extra print is the second Debugger's executed-evidence line, walked through in cell 29).
3. Cell 50's fast-mode labels `past window (hours)` / `forecast lag (hours)` are accurate (`48`, `12`), but in full mode they print step counts under an "hours" label (`288`, `72` ten-minute steps). Non-default path only.
4. Cell 44 typo: "Rows 1's gathered vector" → "Row 1's gathered vector".
5. Cell 72's exercise expected block writes `out: (3, 10, 8) h_n: (2, 3, 8)` with one space; the snippet's `print("out:", ..., " h_n:", ...)` emits two. Values identical.
6. Cell 53's `TypeError` quote matches averaging the `(1152, 15)` object array (`np.mean(data)`), which is what the sentence says; the downstream `train_windows.mean(axis=(0,1))` raises a slightly different message. Not wrong as written.

---

## 8. Prior-round status

| Round | Agent | Outcome |
| :--- | :--- | :--- |
| attempt 1 | `qa-wf8-m05_01_rnn_sequences` | FAIL (4 items: cell 71 solution output, cell 31 rate claim, cell 48/`else:` source attribution, `FAST_DEMO=False` stale fixture) |
| attempt 2 | `qa-wf9-m05_01_rnn_sequences` | FAIL 9/10 (cell 29 non-reproducing `.clone()` counterfactual) → auto-blocked |
| debugger 1 | `dbg-m05-01-1` | patched cells 28–29; bumped attempts |
| author recheck | `author-recheck-m05-01` | re-executed and returned to `review` |
| attempt 3 | `qa-m05-01-final` | FAIL 9/10 (cell 29 ¶2 misdescription, cell 29 `set_to_none=False` counterfactual, cell 51 `weather` claim) → auto-blocked |
| debugger 2 | `dbg-m05-01-2` | patched cell 28 (one print line) + rewrote the three passages; bumped attempts 3 → 4 |
| author recheck | `author-recheck-m05-01` | re-executed (9.5 s) and returned to `review` |
| **attempt 4 (this)** | **`qa-m05-01-final2`** | all four attempt-1 fixes still hold; the attempt-2 and attempt-3 defects are gone and the rewritten passages match fresh measurement; **10/10 → PASS** |

No notebook prose/code, `src/`, `tests/`, `books/`, `PROGRESS.md`, or governance file was modified in this review; the only notebook change is the refreshed execution output, which is inside QA's write scope. `artifacts/tmp/m05_01_rnn_sequences/` (review probes, PDF text dump) was deleted. No git operations were performed.

---

## 9. VERDICT

**VERDICT: PASS** — 10/10 rubric rows PASS on a fresh, independent execution: 9.8 s clean CPU run, `validate --require-executed` PASS, 21/21 code cells replayed byte-identically, 20/20 walkthrough output blocks exact, 5/5 solutions exact, all 20 watch-outs and every count/index/width claim re-executed, the three attempt-3 defects fixed and verified, `FAST_DEMO = False` complete end-to-end, originality 0 shared 8/10/12-grams in prose, ownership and scratch hygiene clean.

Transition: `in_review → ready_to_integrate` with `--verified-cmd "qa final execute+validate+all-gotchas"` and the measured 9.8 s duration.

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 05_sequences\m05_01_rnn_sequences.ipynb (kernel=llm-reasoning-lab, code=25, cells=73)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 25/25 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 and 18 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 8/8 relative links resolve |
| Rewritten link labels | **PASS** — `06_data_loaders` -> **1.8 Training an MLP on handwritten digits**; `04_autograd` -> **1.0 Tensors, computation graphs, and gradients**; the existing M1.1 `nn.Linear` link was relabelled to **1.3 Loss, gradients, and the first learning step** (same target). Headings verified verbatim |
| Referenced gap APIs | **PASS** — `nn.Linear` (owner `m01_01_neuron_classification`, §1.3) and `.backward` (owner `m01_01_neuron_classification`, §1.0) each have a reminder + resolving owner link; no non-M0 referenced API |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 and 18 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

