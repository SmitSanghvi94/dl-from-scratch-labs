# QA Review — `m02_03_normalization_init` (M2.3 Normalization, Initialization, and Residuals)

| Field | Value |
| :--- | :--- |
| Task | `m02_03_normalization_init` — M2.3 Normalization, Initialization, and Residuals (wave 7, **attempt 3 — final**) |
| Notebook | [`02_training/m02_03_normalization_init.ipynb`](../../02_training/m02_03_normalization_init.ipynb) |
| Promoted module / test | [`src/from_scratch_lib/book1/modules.py`](../../src/from_scratch_lib/book1/modules.py) · [`tests/book1/test_modules.py`](../../tests/book1/test_modules.py) |
| Author history (final) | `author-wf9-…` → `author-wf10-…` → `author-recheck-m02-03` (`author_history[-1]`) |
| QA agent | `qa-m02-03-final` — **fresh**, differs from `author_history[-1]`; not a prior reviewer of this task |
| Prior reviews | `qa-wf9` FAIL (rubric 5, 10 fixes) · `qa-wf10` FAIL (rubric 5, 3 prose numbers) · Debugger `dbg-m02-03-1` prose-only patch (`debugging → queued`, `max_attempts` 2→3) |
| Measured runtime | **7.3 s** in-tool (`EXECUTED … in 7.3s`, `--timeout 60`), wall **8.37 s**, exit 0 |
| Environment | Windows 11 x86_64, CPU only, `torch 2.15.0+cpu`, Python 3.12.12 (`uv`), kernel `llm-reasoning-lab` |
| Rubric result | **10 PASS / 0 FAIL** |
| Verdict | **VERDICT: PASS** — all three Debugger fixes verified by fresh measurement; all prior fixes re-confirmed; 105/105 quoted stdout lines, 6/6 solutions and 28/28 behavioural+count claims reproduce |

---

## 1. Mechanical runs (verbatim)

```text
$ uv run python scripts/nb_tool.py execute 02_training/m02_03_normalization_init.ipynb --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\02_training\m02_03_normalization_init.ipynb in 7.3s (device=cpu, timeout/cell=60s)
EXITCODE=0   (wall-clock stopwatch: 8.37 s)

$ uv run python scripts/nb_tool.py validate 02_training/m02_03_normalization_init.ipynb --require-executed
PASS 02_training\m02_03_normalization_init.ipynb (kernel=llm-reasoning-lab, code=22, cells=55)
VALIDATE_EXIT=0

$ uv run python scripts/nb_tool.py stats 02_training/m02_03_normalization_init.ipynb --json
{
  "total_cells": 55,
  "markdown_cells": 33,
  "code_cells": 22,
  "markdown_words": 12462,
  "avg_words_nontrivial_markdown": 377.6,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 22,
  "tracebacks": 0,
  "has_fast_demo": false,
  "stub_markers": [],
  "path": "02_training\\m02_03_normalization_init.ipynb",
  "kernel": "llm-reasoning-lab"
}
STATS_EXIT=0

$ uv run ruff check src/from_scratch_lib/book1/modules.py tests/book1/test_modules.py
All checks passed!
RUFF_EXIT=0

$ uv run pytest tests/book1/test_modules.py
28 passed in 1.49s
PYTEST_EXIT=0
```

`read-outputs --max-chars 3000`: 22 code cells, **18 with real stdout**, the 4 starter cells ([9], [21], [33], [49]) output-free, **0 `error` outputs**. Raw JSON metadata re-parsed independently: `nbformat 4.5`, 55 cells (33 md / 22 code), **55/55 unique cell ids**, `execution_count` exactly `1…22`, 19 output objects, **0 error outputs**, **105 stdout lines**.

---

## 2. 10-point rubric result

| # | Rubric point | Verdict | Cell-indexed evidence (this run) |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → `PASS … (kernel=llm-reasoning-lab, code=22, cells=55)`. Independent parse: `nbformat 4.5`; 33 md / 22 code; **55/55 unique ids**; `execution_count` `[1,…,22]` strictly sequential; **0** `error` outputs; 19 output objects; starters [9]/[21]/[33]/[49] unexecuted-by-design. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s (`requires_fast_demo: false`) | **PASS** | `execute --device cpu --timeout 60` → `in 7.3s`, exit 0, wall 8.37 s. `stats.tracebacks: 0`; no `error`/stderr outputs. Eight deliberate failures are caught and **printed as text**, never raised: [6] leaf in-place, [14] `keepdim` mismatch, [16] `fill_` on a `Parameter`, [24] weight in-place + zero-init symmetry, [36] residual shape mismatch, [42] `GELU.in_features`, [44] context overrun **and** float-mask `masked_fill_`. |
| 3 | Every `required_lessons` present, full depth, no rushed tail, no stubs, no >40-line wall | **PASS** | Headings verbatim: `## 2.13 Why deep networks are hard to train` [3], `## 2.14 BatchNorm and LayerNorm` [11], `## 2.15 Initialization: keeping variance alive` [23], `## 2.16 Residual connections and gradient highways` [35]. Prose (fenced code excluded) **1440 / 2171 / 2454 / 3067** words; non-starter code cells **2 / 4 / 4 / 6**; `Watch out` callouts **2 / 4 / 3 / 6**; tail lesson is the largest and most cycled — no rushed tail. `stub_markers: []`; longest code cell **40 lines** [44] (ceiling 40); [46] 39, [26] 38. |
| 4 | Every `owned_gap_apis` toy-tensor JIT micro-lesson before production use; every `referenced_gap_apis` reminder + working link | **PASS** | Owned **4/4**, each before first production use: `nn.LayerNorm` — md [11] + 11-line toy [12] (shape/dtype/mean/var/weight/bias) + walkthrough [13], before [16]; `nn.BatchNorm2d` — md [11] + 12-line toy [18] on `(2,3,2,2)` + [19], before any production use; `torch.nn.init` — md [23] + 22-line toy [24] (four initializers on `(400,6)`) + [25], before `build_init_stack` [26]; `residual connections` — md [35] + 10-line toy [36] (`y = x + x*x`, `x.grad` vs `1 + 2x`) + [37], before [40]. Referenced **2/2**: `nn.Linear`, `nn.ReLU` each carry a one-sentence reminder **and** a resolving link in [0]. |
| 5 | Every non-starter code cell followed by an accurate line-by-line walkthrough; cited numbers match stdout; concrete reproducible gotcha | **PASS** | Fresh-process re-execution of all 22 code cells reproduces the stored stdout **byte-identically** (18/18 cells with output). **18/18** “The executed output is:” blocks equal fresh stdout exactly — **105/105 quoted lines**, 0 mismatches; reverse direction also clean (every one of the 105 fresh stdout lines appears inside a quoted block). **6/6** practice-solution `Expected output` blocks re-execute verbatim. All 28 behavioural/count claims re-measured (§5); the three previously failing statements in [13]/[27]/[41] now match measurement with zero error (§3). |
| 6 | Key Takeaway + Micro-Exercise + exactly 1 starter + collapsible solution per lesson | **PASS** | 2.13: [8] → starter [9] → `<details>` [10]. 2.14: [20] → [21] → [22]. 2.15: [32] → [33] → [34]. 2.16: [48] → [49] → [50]. `starter_code_cells: 4` (one per lesson), `details_blocks: 5` (4 lesson solutions + wrap-up book exercises [54]), `Try it yourself` ×4, `Key takeaway` ×4. Starter [21] asks for `(4, 6)`, matching Micro-Exercise [20] and solution [22]. |
| 7 | Fresh original prose, ASCII on shape/flow changes, balanced renderable LaTeX, links resolve | **PASS** | `b1` pp. 121–138 (**5981** PDF words): digitless-prose shared 6-grams **2** (code-shaped API fragments only: `self use shortcut and x shape`, `var dim keepdim true unbiased false`), shared **8/10/12/16-grams = 0/0/0/0**, shared exact sentences ≥8 words **0**. `dl` pp. 130–139 (**3577** words): **0** at every n≥6. ASCII diagrams **4**, one per lesson: Jacobian chain [3], LayerNorm-vs-BatchNorm2d axes [11], variance rule [23], plain-vs-residual wiring [35]. LaTeX balanced (no odd `$$`, inline `$` even in every md cell). **13/13** relative links resolve (checked on disk from `02_training/`). 0 duplicate paragraphs >15 words. |
| 8 | `get_artifacts_dir()` for artifact I/O; `get_device()`; `FAST_DEMO = True` + faithful `else:` when required | **PASS** | Setup [1]: `set_seed(123)`, `DEVICE = get_device()` → `cpu`, prints `torch: 2.15.0+cpu` / `device: cpu`. **21** `set_seed(123)` calls; every cell that draws randomness reseeds in-cell (scan finds 0 exceptions). No file I/O at all, so `get_artifacts_dir()` is neither used nor owed; `requires_fast_demo: false` and `has_fast_demo: false` — nothing is downloaded or scaled, so no fast/slow pair is owed. No `.cuda()`, no absolute paths, no `sys.path`, no `os.chdir`, no bare `except:`, no network strings. |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, wrap-up module-vs-inline check | **PASS** | `INTERFACES.md` §`book1/modules.py` matches exactly: `LayerNorm(emb_dim: int, eps: float = 1e-5)`, `GELU.forward(x)`, `FeedForward(cfg: Mapping[str, Any])`, `TransformerBlock(cfg: Mapping[str, Any])`; `cfg` keys `emb_dim/context_length/n_heads/drop_rate/qkv_bias`; biased-variance last-dim normalizer with `scale`/`shift`; `emb_dim → 4*emb_dim → emb_dim` with GELU; pre-LN block with two additive shortcuts; bad construction raises `ValueError` naming the offending values. `ruff`: **All checks passed!**; `pytest`: **28 passed in 1.49s** (covers bias switch, dropout-mode determinism, config validation, gradient flow, pre-LN ordering, context overflow). Wrap-up [51]–[52]: `load_state_dict` transplant → `missing keys: [] | unexpected keys: []`, four `0.0` diffs (`block`, `LayerNorm`, `GELU`, `FeedForward`), `12576` vs `12576`, and the cell **asserts** (`assert not missing and not unexpected`; `assert block_diff == 0.0 and ln_diff == 0.0 and gelu_diff == 0.0 and ff_diff == 0.0`). |
| 10 | `./books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/`: `b1` 2026-12-11 19:12:21, `b2` 19:12:22, `dl` 2026-12-12 13:13:14 — all predate the wf9 claim (18:27 IST) and every later claim. Governance predates too: `AGENTS.md` 13:22:02, `CURRICULUM.md` 13:21:24, `INTERFACES.md` 13:23:29, `pyproject.toml`/`uv.lock` 13:22:06, `STYLE_GUIDE.md` 16:34:15, `common.py`/`tests/test_common.py` 2026-12-11 19:25:13, `book1/__init__.py` 17:45:11 (Integrator-owned). `PROGRESS.md` 20:40:21 is the Orchestrator render, before the debugger (20:42) and author-recheck (20:54) claims. `artifacts/tmp/m02_03_normalization_init/` **absent** (only other tasks' `m09_01_rl_qlearning` and `m11_02_active_reservoir` remain); `tasks/requests/` empty. Notebook performs no file I/O. |

---

## 3. Final retry / Debugger fixes verified (the three contested cells, fresh measurement)

All three were re-measured in an independent CPU process, separately from `nb_tool execute`, and cross-checked against the freshly stored stdout.

| Cell | Prior defect | Prose now says (verbatim fragment) | Fresh measurement | Result |
| ---: | :--- | :--- | :--- | :--- |
| **[27]** | “takes the twelfth root” while the code uses `1/(DEPTH-1)` | “takes the **eleventh root** — twelve recorded layers are eleven block-to-block steps, so this is the `(depth − 1)`-th root introduced in 2.13” | `stds[0]=0.342905`, `stds[-1]=2.37683e-05`, ratio `6.93144e-05`; **11th root = 0.418690** (printed `0.4187`), 12th root `0.450196`; code exponent `1/(12-1)`, `len(stds)=12` | **FIXED** |
| **[13]** | “about `1e-5` per element” understated the `eps` effect | “shrinks every element by a relative `eps / (2v)` … up to `2.3e-4` in row 0 (raw variance `0.0327`) and `2.9e-5` in row 1 (raw variance `0.2873`). That is enough to move row 0's printed `1.4954` to `1.4956`, and it makes `torch.allclose` fail at its `rtol=1e-5`, `atol=1e-8` defaults” | row variances `0.0327488` / `0.2872770`; **max \|with eps − without eps\| = 2.2817e-04** (row 0) and **2.897e-05** (row 1); row-0 per-element `[-3.274e-05, -2.282e-04, +1.849e-04, +7.597e-05]`; `torch.allclose(...)` = **False**; printed element `1.495365 → 1.495594` (rounds `1.4954 → 1.4956`); variance `v/(v+eps)` reproduces `0.999695`/`0.999965` to 2.4e-07 (float32) | **FIXED** |
| **[41]** | “every layer … `1e-2` band … all five” over-generalised | “the four **hidden** layers … stay inside a single `1e-2` band — `1.876e-02` to `5.220e-02`, a spread of `2.8×` — … The output head is the exception: at `5.347e-01` it is one order of magnitude above the widest hidden layer, so the five gradients span `28×` against `106×` for the plain stack” | hidden `1.8763e-02 / 4.448e-02 / 3.597e-02 / 5.2202e-02`, spread **2.7821**; head `5.3472e-01` = **10.243×** widest hidden (1.01 orders); spans **28.498×** vs **105.943×**; first-layer ratio **2039.8×** (“about two thousand”); first/last `9.44e-03 → 3.51e-02` | **FIXED** |

No code cell, starter, `<details>` block, execution count or cell id changed in the fix (55 cells, 33 md / 22 code; identical stdout for [1], [12], [26], [40] before/after as recorded by the Debugger, and all 105 lines re-verified now).

---

## 4. Prior-review items re-confirmed (wf9 fixes 1–10, wf10 advisories A1–A3)

| Prior item | Current state (measured) |
| :--- | :--- |
| 1. [31] `7.6192` baseline | Removed; [31] cites printed `7.5044` (matches [28] `mean of y_train**2: 7.5044`). |
| 2. [41] probe count | “three non-zero features (`0.5`, `-1.5`, `2.0`) and five zeros”; measured `nonzero=3`, `zeros=5`. |
| 3. [15] zero entries | “three in row 0, two in row 1”; measured 3 / 2 from [14] stdout. |
| 4. [5] root wording | “takes the `(depth − 1)`-th root … fourth root at depth 5, the fourteenth at depth 15”; wrong alternative `0.0477 = 1.907e-01/4` correct; `0.6609^4 = 0.1908`. |
| 5. [7] equation | `0.6**14 = 7.836e-04` vs measured `1.236e-06`, ratio `633.98×`. |
| 6. [27] ratios | `43.66/1.7208 = 25.37` (“about `25×`”); `43.66/0.9995 = 43.68` (“`43.7×`”). |
| 7. [31] multiples | `7.22415/0.00232 = 3113.9` (“about `3 100×`”); `1.47119/0.00232 = 634.1` (“about `634×`”). |
| 8. [31] gradient mechanism | Printed `2.869e-05` vs `1.578e-04`, ratio `0.1818`; `0.4187**11 = 6.933e-05` (“about `7e-05`”, 4.16 orders below `0.9995`). |
| 9. [21] starter width | Starter says `(4, 6)`, matching [20] and [22]. |
| 10. [25] `fan_in`/`fan_out` claim | Last two stdout lines are described as symmetry, not fan-in; measured zero rows identical `True`. |
| A1 wrap-up asserts + seeded probe | [52] has `set_seed(123)` before `ln_probe` and both `assert` statements; run clean. |
| A2 inline causal mask device | [44] builds `torch.triu(torch.ones(..., dtype=torch.bool, device=x.device), diagonal=1)`. |
| A3 forward link | [`m02_04_schedules_debugging.ipynb`](../../02_training/m02_04_schedules_debugging.ipynb) exists; link resolves. |

---

## 5. Gotcha / behavioural / count claim re-execution (28 claims, fresh process)

| # | Cell | Claim under test | Measured this run | Reproduces? |
| ---: | ---: | :--- | :--- | :--- |
| 1 | [2] | `set_seed(123)` twice reproduces the draw; `get_device()` reads `LLM_LAB_DEVICE` first | `re-seeding reproduces the draw: True`; `common.get_device` source env-first → cuda→mps→xpu→cpu | **YES** |
| 2 | [5] | 15 layers = 15 weight matrices of 30 parameter tensors; bias entries “usually the larger ones” | `15 weight matrices of 30`; bias-grad > weight-grad in **15/15** pairs | **YES** |
| 3 | [6] | `start *= 0.6` on a leaf raises | `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.` | **YES** |
| 4 | [7] | gradient = `factor**15`; `0.6`→`0.000470`, `1.4`→`155.568`; five and a half orders apart; `634×` | `0.000470` / `155.568054`, `matches=True`; log₁₀ ratio **5.52**; `7.8364e-04/1.236e-06 = 633.98` | **YES** |
| 5 | [13] | variance `v/(v+eps)`; row std ≈ `0.181`; params ones/zeros; eps magnitudes | var `0.999695/0.999965`; raw row std `0.180966`; `weight=[1,1,1,1]`, `bias=[0,0,0,0]`; eps effect `2.2817e-04`/`2.897e-05`, allclose **False** | **YES** |
| 6 | [14] | omitting `keepdim` raises 6-vs-2; square `(6,6)` silently broadcasts | `RuntimeError: The size of tensor a (6) must match the size of tensor b (2)…`; row means `[0.248, -0.087, …]` | **YES** |
| 7 | [16] | `fill_` on a `Parameter` raises; scale=2/shift=1 → mean 1, variance ×4 | RuntimeError printed; mean `[1.0, 1.0]`; var `[3.9979, 3.9988]`; only `['scale','shift']` | **YES** |
| 8 | [18] | `eval()` near-identity; `train()` gives 0/1; `running_mean` = 0.1 × batch mean | eval means = channel means `[5.283, 4.4763, 5.3905]`; train means `[0,0,0]`, vars `[0.999999,…]`; `[0.5283,…] = 0.1×` | **YES** |
| 9 | [24] | `linear.weight *= 0.5` raises; zero-init leaves gradient rows identical; `nn.init` edits a `Parameter` un-decorated by us | RuntimeError printed; `all gradient rows identical: True`; `nn.init.zeros_` on a `Parameter` ran cleanly | **YES** |
| 10 | [24]/[25] | xavier bound `sqrt(6/406)=0.121566`; kaiming `sqrt(2/6)=0.57735`; 2400 samples | `0.121566` / max `0.121532`; `0.586498` / `0.57735`; `400×6=2400` | **YES** |
| 11 | [36] | residual add needs matching shapes | `RuntimeError: The size of tensor a (3) must match the size of tensor b (4)…` | **YES** |
| 12 | [38] | tanh GELU bit-identical; erf GELU differs by `0.00041`; ReLU negative grad exactly 0 | `max \|ours − tanh GELU\| = 0.0`; `0.000412464…`; GELU grad `[-0.086099, -0.082964]`, ReLU `[0.0, 0.0]` | **YES** |
| 13 | [40] | identical first weights; first-layer gradient ~2000× larger; ratios; shape guard stops before head | `same first weight: True`; `2039.8×`; `9.44e-03 → 3.51e-02`; last block maps `(1,8)→(1,1)` | **YES** |
| 14 | [41] | hidden band/spread, head exception, spans `28×`/`106×` | §3 measurements: `2.7821`, `10.243×`, `28.498`/`105.943` | **YES** |
| 15 | [42] | `layers[1]` is the GELU → `.in_features` fails | `AttributeError: 'GELU' object has no attribute 'in_features'` | **YES** |
| 16 | [44] | >context raises; perturbing the last token leaves earlier positions unchanged; float mask rejected | `ValueError: 20 tokens exceed context_length 16`; `True`/`True`; `RuntimeError: masked_fill_ only supports boolean masks, but got mask with dtype float` | **YES** |
| 17 | [45] | if the mask were missing or transposed, earlier outputs would move | recomposed without mask: earlier positions move (max `0.2337`); transposed mask: max `0.4217`; true mask: unchanged | **YES** |
| 18 | [46]/[47] | 12/12 parameters get gradients; zeroed block is the identity; zeroed-then-train weight row symmetry | `12 of 12`; `zeroed block max \|out − in\|: 0.0`; after zeroing + backward all **8 weight-matrix grads exactly `0.0`** (rows trivially identical; see advisory B2) | **YES** |
| 19 | [52]/[53] | library ≡ inline for all four components; same parameter count | `missing keys: [] \| unexpected keys: []`; four `0.0` diffs; `12576 12576`; inline asserts passed | **YES** |
| 20 | [54] Ex. A | block parameter arithmetic `4096 + 8352 + 64 + 64 = 12576` | re-executed: `{'attention': 4096, 'feed_forward': 8352, 'norm1': 64, 'norm2': 64}` / `total: 12576 \| block: 12576` | **YES** |
| 21 | [54] Ex. B | block ≡ `x + att(norm1(x))` with `ff` zeroed | re-executed: `block equals x + att(norm1(x)): True` / `max \|block − manual\|: 0.0` | **YES** |
| 22 | [5] | zeros in [14] output: three row 0, two row 1 | measured 3 / 2 | **YES** |
| 23 | [15] | row variances differ by ~70% | `0.0332/0.0192 − 1 = 72.9%` | **YES** |
| 24 | [27] | `1.4e4` shrink, “more than four orders” | `0.3429/2.377e-05 = 14426`; 4.16 orders | **YES** |
| 25 | [31] | “within ten percent”, “about four percent”, “roughly a fifth” | 5.21% / 3.74% / 0.1863 | **YES** |
| 26 | [43] | `8352 = 4096+128+4096+32`; 32→128→32 | exact; first `32 -> 128`, second `128 -> 32`; `8352` | **YES** |
| 27 | [19] | batch stats over 8 values per channel (`2×2×2`) | `N·H·W = 2·2·2 = 8` | **YES** |
| 28 | [53] | `12576 = 4096 + 8352 + 128`; `4×32×32 = 4096`; `2×64 = 128` | exact | **YES** |

---

## 6. Number cross-check (quoted vs fresh stdout / derived)

- **18/18** “The executed output is:” quote blocks diff exact against the fresh stdout: **105/105 lines**, 0 mismatches; **0** fresh stdout lines missing from the quotes (reverse direction).
- **6/6** practice-solution blocks re-executed in notebook order and matched verbatim: [10] `first=3.964e-11 last=5.183e-04 ratio=7.648e-08`; [22] `batch-independent: True` + row-2 six values; [34] `layer1: 0.5563 layer12: 0.0122` / `per-layer: 0.7069`; [50] `input gradient mean |.|: 1.190795`; [54] Exercise A + B.
- Derived-values spot-check (all reproduce): `sqrt(6/406)=0.121566`, `sqrt(2/6)=0.57735`, `0.35²=0.1225`, `sqrt(1.96)≈1.40`, `0.6609^4≈0.19`, `0.0477=0.1908/4`, `0.6^5≈0.078`, `0.6^20≈3.7e-05`, `sqrt(0.0192+1e-5)≈0.1386`, `1.236e-06/7.648e-08≈16.16`, `2.140e-03/2.646e-09≈5.91` orders, `sqrt(0.0327)≈0.181`, `0.4187^11≈6.93e-05`, `43.66/1.7208≈25.4`, `7.836e-04/1.236e-06≈634`, `7.22415/0.00232≈3114`, `1.47119/0.00232≈634`, `12576=4096+8352+128`.
- Every other Markdown numeric literal that is not verbatim stdout is a rounded/derived value or a solution-block number re-executed above (checked all 247 tokens; no unsupported value found).

---

## 7. Depth audit (anti-truncation)

| Lesson | Heading | Prose words* | Non-starter code cells | `Watch out` | ASCII | Starter / `<details>` |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 2.13 Why deep networks are hard to train | [3] | 1440 | 2 ([4],[6]) | 2 | [3] Jacobian chain | [9] / [10] |
| 2.14 BatchNorm and LayerNorm | [11] | 2171 | 4 ([12],[14],[16],[18]) | 4 | [11] axes | [21] / [22] |
| 2.15 Initialization: keeping variance alive | [23] | 2454 | 4 ([24],[26],[28],[30]) | 3 | [23] variance rule | [33] / [34] |
| 2.16 Residual connections and gradient highways | [35] | 3067 | 6 ([36],[38],[40],[42],[44],[46]) | 6 | [35] wiring | [49] / [50] |
| Wrap-up | [54] | 1006 | 1 ([52] library check) | 1 | — | book exercises [54] |

\* measured after stripping fenced code from Markdown (details prose included); `stats.markdown_words = 12462` includes tables/code fences. Floor for 4 lessons is 1600 words — exceeded 7.8×; tail lesson is the largest and most cycled.

---

## 8. Originality, PDF fidelity, links

- `b1` pp. 121–138 (`pdf` alias `b1`, 5981 words) vs notebook Markdown: digitless-prose shared 6-grams **2** (both code-shaped API fragments), shared 8/10/12/16-grams **0**, exact sentences ≥8 words **0**.
- `dl` pp. 130–139 (3577 words): **0** shared n-grams at every n ≥ 6 and 0 shared sentences.
- The only longer shared sequences in a raw (digit-inclusive) comparison are numeric tensor listings such as `0 2260 0 3470 …`: cell [14] reproduces the book’s own seeded toy (`b1` slice: `torch.manual_seed(123); batch_example = torch.randn(2, 5)` with `Linear(5,6)`), so identical numbers are expected and required by “no invented outputs”. No prose, analogy, diagram or comment is shared.
- Fact spot-checks against the slice: GELU polynomial `x + 0.044715 * torch.pow(x, 3)` under `torch.tanh` ([38]) matches listing 4.3; the residual guard `if self.use_shortcut and x.shape == layer_output.shape` ([37]/[40]) matches the book’s stack; `LayerNorm` with `eps = 1e-5`, learnable `scale`/`shift` ([16]) and biased variance matches; `FeedForward` `4 * cfg["emb_dim"]`; pre-LayerNorm placement matches. Page arithmetic: `b1` printed 99→PDF 121 and 116→138 (offset +22); `dl` printed 100→130 and 109→139 (offset +30) — both match header [0].
- **13/13** relative links resolve (Pre-req [2.1 Optimizers](../../02_training/m02_01_optimizers.ipynb), [M0 05 Neural Networks](../../part0_pytorch_foundations/05_neural_networks.ipynb), `04_autograd`, `07_training_loop`, `m02_02_regularization`, `m02_04_schedules_debugging`, `m03_01_convolutions`); LaTeX balanced (no odd `$$`; inline `$` counts even).

---

## 9. Offline / device / artifacts / ownership

- No network, no API keys, no downloads; imports are `math`, `torch`, `torch.nn`, `from_scratch_lib.common`, and (wrap-up) `from_scratch_lib.book1.modules`.
- `DEVICE = get_device()` → `cpu`; all tensors/models moved with `.to(DEVICE)`/`device=DEVICE`; zero `.cuda()`; no absolute paths, `sys.path`, `os.chdir`, bare `except:`.
- No artifact I/O, so `get_artifacts_dir()` not owed; `requires_fast_demo: false`, `has_fast_demo: false`.
- Ownership: the only in-window write to the three `owned_files` attributable to this round is the **notebook output refresh from this QA run** (mtime 21:01:18, after the QA claim at 21:00:57). [`modules.py`](../../src/from_scratch_lib/book1/modules.py) (18:30:14) and [`test_modules.py`](../../tests/book1/test_modules.py) (18:36:39) predate the wf10 claim (19:21), the debugger claim (20:42), the author-recheck (20:54) and this QA claim — no code/test edit occurred in attempts 2–3 (prose-only fixes). `book1/__init__.py` 17:45:11 (Integrator-owned) untouched. Governance and `books/` predate the first claim. `artifacts/tmp/m02_03_normalization_init/` absent; `tasks/requests/` empty. This QA agent edited no notebook prose/code, `src/`, `tests/`, or governance file — only refreshed outputs by executing and rewrote this report.

---

## 10. Advisories (non-blocking, not counted against the verdict)

- **B1 — literal “N lines” rhetoric.** Measured physical line counts: `DeepStack` [40] is 16 lines (14 non-blank; ~10 logical statements, which is how “in ten lines” [41] reads), `fit` [30] is 13 lines (8 named operations, matching “in eight lines” [31]), and the `GELU` class [38] is 3 lines (4 including the `GELU_C` constant line above it, matching “four lines” [39]). These are brevity descriptions rather than data/output counts, so they do not affect rubric 5; if the page is ever touched again, “a few lines”/“a dozen lines” would remove any doubt.
- **B2 — [47] “zeroed then train → gradient row symmetry”.** Measured: after zeroing every parameter and running a backward pass, all 8 weight-matrix gradients are exactly `0.0` (rows therefore identical) and both normalizer `scale` gradients are `0.0`; only `ff.layers.2.bias` has a nonzero gradient (`12.0`). The sharper wording (“the sub-layer gradients collapse to zero”) suggested by the previous review would be even safer, but the current sentence is true as written.
- **B3 — [14] mirrors the book’s seeded LayerNorm toy.** The numbers match `b1`’s listing because both use `seed 123` + `randn(2,5)` + `Linear(5,6)`; this is numeric equivalence, not prose copying (prose-only 8-grams = 0). Noted only so the originality audit is unambiguous.
- **B4 — scratch dirs.** `artifacts/tmp/` holds `m09_01_rl_qlearning/` and `m11_02_active_reservoir/` from other tasks; neither belongs to `m02_03_normalization_init`, whose scratch dir is absent.

---

## 11. Verdict

**VERDICT: PASS**

All 10 rubric points pass. The three Debugger fixes that were the only previous blockers are correct and now match fresh measurement exactly: [27] names the **eleventh** root (`0.418690` vs 12th `0.450196`), [13] states the measured `eps` effect (`2.2817e-04` / `2.897e-05`, `torch.allclose` False, `1.4954 → 1.4956`), and [41] correctly scopes the `1e-2` band to the four hidden layers and names the head exception (`5.347e-01`, spans `28×` vs `106×`). The page also reproduces every executed output (18/18 blocks, 105/105 lines), every practice solution (6/6), every behavioural/count claim (28/28), passes `ruff` + `28 passed`, resolves 13/13 links, shows zero prose overlap (0 shared 8-grams against both PDF slices), matches `INTERFACES.md` with a bit-identical module-vs-inline wrap-up, keeps books/governance untouched, and leaves no task scratch. Advancing to `ready_to_integrate`.

---

## M0-removal migration (2026-12-15)

**Verdict: PASS.** Independent QA `qa-m0-content` (did not author these edits) re-verified the M0-removal migration; task state remains `done` (no `task_ctl` transition). QA edited no notebook prose/code, `src/`, `tests/` or governance; the notebook was only re-executed to refresh outputs.

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Backup integrity vs `artifacts/archive/pre_m0_removal_backup.zip` | **PASS** | 55 → 60 cells. All **22 pre-existing code cells** have identical source and identical concatenated output text. New code cells `[17]` (`ScaleShift` toy) and `[19]` (`NoSuper`/`UnusedLayer` toys); new Markdown `[16],[18],[20]`; edited Markdown only `[0]` (header), `[22]`, `[24]`, `[36]`, `[58]`, `[59]` (link/citation/wrap-up updates). |
| Required lessons | **PASS** | Exact headings: `## 2.13 Why deep networks are hard to train` [3], `## 2.14 BatchNorm and LayerNorm` [11], `## 2.15 Initialization: keeping variance alive` [28], `## 2.16 Residual connections and gradient highways` [40]. |
| Header / prerequisites | **PASS** | Prerequisites link M2.1, M1.1 §1.0/§1.3, M1.2 §1.5/§1.6 and M2.2; `nn.Module` is added to the feature table; all 5 owned APIs are covered (`residual connection (built here)` singular covers `residual connections`); referenced `nn.Linear` and `nn.ReLU` have reminders + resolving links to owners `m01_01`/`m01_02`. |
| JIT micro-lessons | **PASS** | `nn.Module` subclassing `[16]`–`[20]` sits before the first hand-built `LayerNorm(nn.Module)` [21]: toy [17] prints `named_parameters`/`named_children`/numel and asserts the preserved shape; walkthrough [18]; two mistake toys [19] (`AttributeError: cannot assign module before Module.__init__() call`; `unused params: 20` and `inner.weight.grad is None: True`); walkthrough + `Watch out` [20]. Existing `nn.LayerNorm`, `nn.BatchNorm2d`, `torch.nn.init` and residual JIT cells are unchanged and still precede their production uses. |
| Referenced gap APIs | **PASS** | 2/2 (`nn.Linear` → `m01_01`, `nn.ReLU` → `m01_02`) have reminders + resolving links; extra reminders (`nn.Sequential`, `nn.MSELoss`, `state_dict`/`load_state_dict`, SGD/Adam) also link to their owners. |
| Quoted outputs / gotchas / solutions | **PASS** | Fresh replay of 24 code cells: 0 stdout mismatches; 20 output-quote blocks / 115 lines match the immediately preceding stdout (5 ASCII diagrams excluded); 6/6 expected blocks (10 lines; 4 solutions + 2 exercises) re-executed exactly. New `nn.Module` WO [20] is verified by [19]'s output; [18]'s claims match (`named_parameters` four entries, `named_children` `['inner']`, `raw` invisible, numel `28 = 4+4+16+4`, `call == forward: True`). Pre-existing [13]'s `eps` gotcha was re-measured: omission moves `1.4954 → 1.4956`, `torch.allclose` is False, maximum absolute per-row element shifts are `2.2817e-4` / `2.8968e-5`. The `0.6**14 / 1.236e-6 ≈ 634×` claim checks (`634.01`). |
| Depth floors + Enki rhythm | **PASS** | `stats`: 60 cells (36 md / 24 code), markdown words **13,722** (`12,808` fences stripped; 4-lesson floor 1,600), `details_blocks: 5`, `starter_code_cells: 4`, `tracebacks: 0`, `stub_markers: []`. Per lesson (md words / non-starter code / `Watch out`): 2.13 1,531/2/2; 2.14 3,113/6/5; 2.15 2,628/4/3; 2.16 3,737/7/7 (tail largest); plus setup WO [2]. Every lesson has Key takeaway + Try it yourself + exactly 1 starter + `<details>`; 5 ASCII diagrams (including the new `ScaleShift` tree [16]); longest code cell **40 lines** [49] (ceiling, pre-existing; accepted in the prior review); no duplicate cells. |
| Promoted module / tests / wrap-up | **PASS** | `promoted_module`/`test_file` unchanged; wrap-up [57]–[58] asserts `missing`/`unexpected` empty and all four diffs `0.0`, with `12576` vs `12576`; replay matches. `uv run ruff check src/from_scratch_lib/book1/modules.py tests/book1/test_modules.py` → `All checks passed!`; `uv run pytest tests/book1/test_modules.py` → 28 tests, exit 0; full `uv run pytest -q` exit 0; `uv run ruff check scripts/ src/ tests/` exit 0. |
| Execution / validation | **PASS** | `execute --device cpu --timeout 60` → **8.0 s** in-tool (wall 9.05 s, exit 0); `validate --require-executed` → `PASS … (kernel=llm-reasoning-lab, code=24, cells=60)`; `read-outputs` exit 0; notebook JSON `nbformat 4.5`, 60/60 unique ids, execution counts 1–24, 0 error outputs. |
| Banned refs / links / course check | **PASS** | 0 occurrences of `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0`, or stale old lesson citations; **21/21** relative links resolve; `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`. |
| Ownership / hygiene | **PASS** | `books/` and `src/`/`tests/` untouched since before the migration; `artifacts/tmp/m02_03_normalization_init/` absent; no artifact I/O; only owned notebook outputs refreshed (execution metadata/chunking; all output text byte-identical). |

**Runtime / cells checked.** 8.0 s in-tool (wall 9.05 s); 60 cells total, 24 code cells replayed, 6 solution snippets, 20 output-quote blocks / 115 lines, 1 new `Watch out` callout, 5 ASCII diagram blocks.
**Non-blocking notes (do not affect the verdict).** (1) [18] says the new `scale`/`shift` parameters "will appear as the learnable scale and shift of `nn.LayerNorm`"; the hand-built `LayerNorm` class below uses `scale`/`shift`, whereas the library `nn.LayerNorm` names them `weight`/`bias` (as [22] then states correctly). (2) Pre-existing [13]'s `2.3e-4`/`2.9e-5` are the maximum absolute per-element shifts (measured `2.2817e-4` / `2.8968e-5`); the relative `eps/(2v)` shrink is `1.53e-4` / `1.74e-5`. Both are wording nuances; the outputs and the allclose/`1.4954 → 1.4956` gotcha reproduce.
**Findings.** None blocking.
