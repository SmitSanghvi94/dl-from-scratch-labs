# QA Review — `m11_02_active_reservoir` (M11.2 Active Learning and Reservoir Computing)

- **Task:** `m11_02_active_reservoir` · module **M11** · book `dl` · **PDF pages 560–586 + 631–651** (printed **530–556 + 601–621**)
- **Notebook:** `11_electives/m11_02_active_reservoir.ipynb` — 68 cells (39 Markdown / 29 code), kernel `llm-reasoning-lab`, `nbformat 4.5`, `execution_count` 1–29 contiguous
- **Task flags:** `promoted_module: null`, `test_file: null`, `requires_fast_demo: false`, `attempts: 3`, `max_attempts: 3`
- **Round:** attempt 3, after the Debugger fix (`dbg-m11-02-1`, 18:14–18:20 Z) and the author recheck (`author-recheck-m11-02`, 18:21–18:28 Z).
- **QA reviewer:** `qa-m11-02-final` — fresh, did not author this notebook and did not review a previous attempt. Claimed `2026-12-12T18:30:45Z`; freshness holds (`author_history[-1] = author-recheck-m11-02 ≠ qa-m11-02-final`). Transitioned `review → in_review` by the claim.
- **Scope:** all 10 rubric points. Independent full replay of all 29 code cells in a fresh process; all 25 `> **Watch out:**` callouts re-executed or re-measured; all 4 `<details>` solutions executed verbatim; every walkthrough output block cross-checked against fresh stdout; PDF fidelity and 6/8/10/12-gram originality against the two page slices; links, offline, device, ownership and scratch audits. The three prior-round prose defects (cell 55 symmetry claim, cell 47 "all hover near 0.5", cell 13 "final model", cell 0 printed-page line) are **independently confirmed fixed** (§7).
- **Write scopes used:** refreshed notebook outputs (`nb_tool.py execute`) + this report only. No notebook prose/code, `src/`, `tests/`, `books/`, `PROGRESS.md`, governance, or git operations.
- **Result:** **PASS** — 10/10 rubric points. Two non-blocking wording advisories only (§10).

---

## 1. Measured runtime, validation, stats

| Check | Command | Result |
| :--- | :--- | :--- |
| Execution | `uv run python scripts/nb_tool.py execute 11_electives/m11_02_active_reservoir.ipynb --device cpu --timeout 60` | `EXECUTED … in 10.0s (device=cpu, timeout/cell=60s)`, exit 0; wall clock incl. `uv` startup **11.1 s** |
| Validation | `uv run python scripts/nb_tool.py validate … --require-executed` | `PASS (kernel=llm-reasoning-lab, code=29, cells=68)` |
| Stats | `uv run python scripts/nb_tool.py stats … --json` | see JSON below |
| Outputs | `uv run python scripts/nb_tool.py read-outputs … --max-chars 100000` | all 25 walkthrough output blocks reproduced verbatim |
| Independent replay | fresh process, all 29 code cells `exec`'d in order, stdout compared byte-for-byte | **29/29 identical, `mismatched=0`**, zero replay tracebacks |
| Solutions | all 4 `<details>` Python snippets executed verbatim | **4/4 EXACT** match with the documented "Expected output" |
| Faithful full config | temp copy with `FAST_DEMO = False`, `execute --timeout 300` | `EXECUTED … in 14.9s` (wall 15.95 s), exit 0, `validate --require-executed` PASS, `tracebacks: 0` — else branch complete and runnable |

Budget: **10.0 s ≪ 60 s**. `LLM_LAB_DEVICE=cpu` honoured; setup cell 1 prints `torch: 2.15.0+cpu` / `device: cpu` / the `config` line. No network tokens (`urllib`, `requests`, `http`, `hf_hub`, `socket`, `download`, `open(`: none) → offline-safe. No file I/O at all, so no `get_artifacts_dir()` call is needed.

```json
{
  "total_cells": 68,
  "markdown_cells": 39,
  "code_cells": 29,
  "markdown_words": 8839,
  "avg_words_nontrivial_markdown": 226.6,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 29,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "11_electives\\m11_02_active_reservoir.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

### Depth floors (`STYLE_GUIDE.md` §5), measured per lesson

Word counts below exclude fenced code blocks and HTML tags (`stats` reports 8839 including fences).

| Lesson | cells | Markdown words | code cells (prod. + starter) | md→code→md cycles | `Watch out` | `<details>` | starter | ASCII diagram |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- | :---: |
| 11.5 Active learning | 3–18 | 1876 | 6 + 1 (cell 17) | 6 | 6 | 1 (18) | 17 | 1 (cell 3) |
| 11.6 Reservoir computing | 19–34 | 1818 | 6 + 1 (cell 33) | 6 | 6 | 1 (34) | 33 | 1 (cell 19) |
| 11.7 Lorenz system | 35–52 | 1864 | 7 + 1 (cell 51) | 7 | 7 | 1 (52) | 51 | 1 (cell 35) |
| 11.8 Comparison | 53–66 | 1488 | 5 + 1 (cell 65) | 5 | 5 | 1 (66) | 65 | 1 (cell 53) |
| Wrap-up | 67 | 558 | 0 | – | 0 | 1 (exercises) | – | 0 |

Totals: **8119 Markdown words** excluding fenced code (floor 1600 for 4 lessons), **4 ASCII diagrams** (floor 3; one per lesson), **25 `Watch out` callouts** (floor 1/lesson; 24 inside lessons + cell 2 setup), **5 `<details>`** (4 lesson solutions + wrap-up exercises), **exactly 4 starter cells** (`17, 33, 51, 65`). Longest code cell **24 non-blank lines** (cell 10), next 23 (cell 24); none over 25, none near the 40-line ceiling. Stub markers: none. Duplicate Markdown cells: none. Unbalanced `$`: none. **All 12 relative notebook links resolve on disk** (cells 0, 7, 21, 55, 57, 67). No `.cuda()`; 7 `torch.manual_seed` calls plus `set_seed(123)`.

---

## 2. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` PASS; `nbformat 4.5`; 68 cells / 39 md / 29 code; `tracebacks: 0`; all 29 code cells executed, `execution_count` 1–29 contiguous. |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s when required | **PASS** | 10.0 s, exit 0, wall 11.1 s. Only deliberate exception handling: cell 24 `try/except RuntimeError` around `complex.max()`; cell 26 emits exactly 2 NumPy `RuntimeWarning`s to stderr (no traceback), matching the 2 stored warning lines. |
| 3 | All `required_lessons`, full incremental depth, no rushed tail, no stubs, no >40-line wall | **PASS** | Headings exactly `## 11.5` (3), `## 11.6` (19), `## 11.7` (35), `## 11.8` (53). Each lesson 1488–1876 words, 5–7 production code cells, 5–7 cycles. `stub_markers: []`; longest code cell 24 lines. |
| 4 | `owned_gap_apis` get a toy JIT micro-lesson before use; `referenced_gap_apis` get reminder + working link | **PASS** | "active learning": `### Just-in-time micro-lesson: the uncertainty score` + 3-row toy probability table (cell 4) + walkthrough (5) before the buying loop (10). "reservoir computing": `### Just-in-time micro-lesson: what a reservoir step is` + 5-neuron one-step (20) + walkthrough (21) before `make_reservoir` (24). `torch.randn` reminder + link cell 7; `nn.Linear` reminder + link cell 57; both also in header cell 0; links resolve. |
| 5 | Every non-starter code cell followed by accurate walkthrough; claims about executed output match stdout, concrete reproducing gotcha | **PASS** | 29/29 code cells replay byte-identically, so every fenced output block is verbatim. 25/25 `Watch out` callouts reproduced or are explicit prose/plot statements (§5). All quoted shapes/numbers exact (§4). Cell 55's repaired symmetry explanation reproduces (§7). |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + `<details>` solution | **PASS** | 11.5: 16 → 17 → 18; 11.6: 32 → 33 → 34; 11.7: 50 → 51 → 52; 11.8: 64 → 65 → 66. All 4 solutions executed verbatim: `0.981` / `[0.969, 0.981, 0.988, 0.988, 0.994]`; `0.0168/0.1354/0.3404` and `0.0000/0.0000/0.0500`; `0.793`; `0.111180` / `480` — **4/4 exact**. |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced LaTeX; PDF spot-check | **PASS** | Originality: 0 shared 10-grams and 0 shared 12-grams; longest shared token run = 9 (`estimate the largest lyapunov exponent of the lorenz system`) — technical phrase, not copied prose. 4 aligned ASCII diagrams (3, 19, 35, 53); LaTeX balanced in every md cell. PDF fidelity verified on 12 concepts, including the corrected p. 642 quote (§8). |
| 8 | Artifact I/O via `get_artifacts_dir()`; device uses `get_device()`; `FAST_DEMO` + faithful `else:` | **PASS** | No file I/O and no network in any code cell (nothing needs `get_artifacts_dir()`). `set_seed(123)` + `get_device()` printed in cell 1; 7 explicit `torch.manual_seed`; reservoir built with a local `torch.Generator`, independent of prior draws; no `.cuda()`. `FAST_DEMO = True` with a complete `else:` (100 per class, budget 25, 50 trials, 300 neurons, 10 000 steps, split 0.50) executed end-to-end in **14.9 s** and validated. |
| 9 | Strict file ownership; promoted module/test (if any) match `INTERFACES.md`, ruff + pytest, wrap-up cell | **PASS (N/A module)** | `promoted_module: null`, `test_file: null` → no module, no test, no library-check cell required; `INTERFACES.md` states M11 promotes nothing. `owned_files` = this notebook only; no `src/`, `tests/`, `__init__.py` change in the debugger/author window. |
| 10 | `books/` and governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11 19:12 / 2026-12-12 13:13 (pre-task). `AGENTS.md`, `CURRICULUM.md`, `INTERFACES.md`, `pyproject.toml`, `uv.lock` all predate the task windows; `PROGRESS.md` 23:37:40 local and `STYLE_GUIDE.md` 23:43:50 local (18:13:50 Z, 20 s before the debugger claimed) belong to the Orchestrator/integrator, not to this task's workers. `artifacts/tmp/` contains only other tasks' dirs; **no `artifacts/tmp/m11_02_active_reservoir/`**. QA's temp files live outside the repo. |

---

## 3. Required-lesson coverage

All four `required_lessons` strings are present verbatim as `##` headings, in order: `11.5 Active learning and uncertainty sampling` (cell 3), `11.6 Reservoir computing` (19), `11.7 The Lorenz system` (35), `11.8 Comparing classical and deep approaches` (53). The tail lesson (11.8) is not rushed: 1488 words, 5 production code cells (linear least squares → MLP → comparison table → rollout → blobs), each with a walkthrough and a `Watch out`. Module line is **M11 · Electives**, source `dl`, topic present, printed/PDF page lines match the task manifest (`530–556 + 601–621` / `560–586 + 631–651`). Notebook title `11.2` matches CURRICULUM's M11.2 and the task ID; lessons carry the task-mandated 11.5–11.8 numbering — no module mismatch.

---

## 4. Quoted-number ledger (fresh measurement vs notebook claim) — all exact

Every value below was re-derived from an independent replay (not copied from stored outputs). Representative checks, with the values called out in this round's brief in bold:

| Cell | Notebook claim | Fresh measurement | Verdict |
| ---: | :--- | :--- | :--- |
| 4/5 | `(3, 2)`, max prob `[0.99, 0.55, 0.85]`, margins `[0.98, 0.1, 0.7]`, least-confident `1`, ascending-sort margins `[-0.98, -0.1, -0.7]` | identical; `argmin` of flipped margins buys row 0 (most confident) | EXACT |
| 6/7 | `(80,2)` / `(160,2)` / `(160,)` int64, counts `[80, 80]`, means `[-2.026, 0.071]` / `[2.067, -0.094]` | identical | EXACT |
| 8/9 | same-data `0.9938`, fresh `0.985`, `3` trainable numbers | `0.99375` / `0.985` / `3` | EXACT |
| 10/11 | seed-only accuracy `0.969` | `0.96875` | EXACT |
| 12/13 | `0.994`/`0.994`, `15` bought, `17` annotated, mean \|x\| `1.845`/`0.639`, mean max-prob `0.909`/`0.74` | `0.99375`/`0.99375`, 15, 17, `1.84455`/`0.63878`, `0.90918`/`0.74013` | EXACT |
| 14/15 | round 1/5/10/15 `0.969/0.963/0.979/0.988` vs `0.969/0.984/0.995/0.993`; final `0.988`/`0.993`; round-2 crossing `0.965` vs `0.911`; round-3 `0.947` vs `0.974`; end gap `0.005` | identical; random>unc on **exactly `[2]`**; round 2 `0.965` vs `0.91125`, round 3 `0.946875` vs `0.974375`, final `0.988125`/`0.993125`, gap `0.005` | EXACT |
| 20/21 | `A_small (5,5)`, next state `[0.389, 0.556, 0.533, 0.508, 0.461]` | identical | EXACT |
| 22/23 | `(5,5)` broadcast, first row five `0.389`, no error/warning | identical; all columns identical | EXACT |
| 24/25 | `635 of 6400` edges, radius `1.74`→`1.1`, `complex64`, first eigenvalue `-0.2183+1.0781j`, `"max_all" not implemented for 'ComplexFloat'`, ~8 edges/neuron, `W_in` within ±0.1 | identical; 7.938 edges/neuron; `max|W_in|` `0.09884` | EXACT |
| 26/27 | naive `nan`; `torch.sigmoid(800)=1.0`, `(-800)=0.0`; two `RuntimeWarning`s | identical; exactly 2 `RuntimeWarning:` lines | EXACT |
| 28/29 | `(2000,1)` signal, `(80,1999)` states; period ≈126 steps; transposed Gram `1999×1999` | `125.66` steps; `R@R.T (80,80)` vs `R.T@R (1999,1999)`; inverse finite | EXACT |
| 30/31 | `(1,80)` readout, one-step MSE `0.000882`, first preds/targets, 1798 columns | `0.00088230`; `[-0.551,-0.592,-0.631]` / `[-0.585,-0.625,-0.663]`; 1798 | EXACT |
| 36/37 | `(2000,3)`; **x `-19.239..21.219`, y `-25.360..28.948`, z `0.951..53.555`**; `trajectory[0]` = initial state | identical; `trajectory[0] = [1.0, 1.0, 1.0]` | EXACT |
| 38/39 | dt `0.005/0.01/0.02` finite `5.048e1/5.356e1/6.145e1`; dt `0.05` not finite, `nan`; "within about 15 %" | `50.4832/53.5555/61.4460/nan`; max deviation **14.73 %** | EXACT |
| 40/41 | 2000 points; correct axis `0..19.99`; reused sine axis `0..99.95` (5×) | identical; ratio 5.00 | EXACT |
| 42/43 | low `[-19.24,-25.36,0.95]`, high `[21.22,28.95,53.56]` | identical | EXACT |
| 44/45 | separations `9.537e-07 … 2.659e-03`; first >1.0 at `1454`; ~`14.5` time units; ~1000× in 900 steps | identical; 14.54 time units; ratio `929.49` | EXACT |
| 46/47 | cond **`9.45e+09`**; λ `1e-4` → max\|W\| `396.00`, MSE `61955.8047`; λ `0.01` → `19.49`, `0.0270`; 899 training pairs | `9.446e+09`; `396.00`/`61955.8047`; `19.49`/`0.0270`; R_train `(80,899)` | EXACT |
| 48/49 | `(3,80)`=`240`; val MSE `0.028637`; rollout `1000`; `15.282` / `111.131` | identical; splits 999/999 | EXACT |
| 54/55 | **`(4,3)`**, **`12`** numbers, MSE **`0.240655`**; no-bias **`9`** numbers, **`0.232624`** | identical; no-bias improves by `0.008031` | EXACT |
| 56/57 | `227` numbers; train loss `0.059581`; val MSE `0.084202`; 899 pairs | identical | EXACT |
| 58/59 | table `12 / 240 / 227`, `0.240655 / 0.028637 / 0.084202`; "three times better" | identical; MLP/reservoir ratio `2.940` | EXACT |
| 60/61 | `15.282 / 111.131 / 86.574 / 144.430`; "nearly six times worse"; one-step "only three times worse" | identical; rollout ratio `5.665`; one-step `2.940` | EXACT |
| 62/63 | blobs `1.0` full, `0.975` fresh, `82` numbers; classical `0.9938`/`0.985` with `3` | identical | EXACT |
| 66 (solution) | `0.111180` MSE, `480` numbers for 160 neurons | identical; `3×160 = 480` | EXACT |
| 67 | "`0.984` versus `0.963` at round 5, averaged over ten runs"; `15.282`/`111.131` | round 5 `0.984375` vs `0.9625`; identical | EXACT |

Total: **30+ quoted-number checks, all exact**, including the six specifically requested (`(4,3)`, `12`, `0.240655`, `9`, `0.232624`, `9.45e+09`) and the three Lorenz ranges.

---

## 5. Gotcha / behavioural re-run ledger — all 25 `Watch out` callouts

Each was re-executed in the independent replay (which reproduced every stored stdout) or in targeted perturbation tests. Cells 2 and 43 are deliberate prose/plot statements without executable assertions.

| Cell | Claim under test | Measurement | Verdict |
| ---: | :--- | :--- | :--- |
| 2 | sizes live in `config`; editing a literal desynchronises fast/full branches | design affirmation, no executable assertion | OK (prose) |
| 5 | ascending `sort(dim=1)` flips margin signs; `argmin` then buys the most confident | reproduced: `[-0.98, -0.1, -0.7]`, argmin → row 0 | REPRODUCED |
| 7 | empirical means `-2.026/2.067`; moving the seed changes the accuracies | reproduced in substance: a blob-seed swap changes all ten-run curve points, round-2 values and full-training/holdout accuracies; the 2-label accuracy can coincide at `0.969` — see advisory §10.1 | REPRODUCED (advisory) |
| 9 | same-data scoring is optimistic (`0.9938` vs fresh `0.985`) | reproduced | REPRODUCED |
| 11 | delete-before-read can buy the same point twice with no error | reproduced exactly: seed 1 → 17 annotated, **16 unique, 1 duplicate**, no exception | REPRODUCED |
| 13 | one seed-1 run ties at `0.994`; other seeds move the result | reproduced: random finals seed 1–4 = `0.9938/0.9812/0.9938/0.9875`, uncertainty `0.9938` ×4 | REPRODUCED |
| 15 | crossing is at the **start**: random leads only at round 2 (`0.965` vs `0.911`); from round 3 uncertainty is above; finish `0.993` vs `0.988`, gap `0.005` | reproduced: random>unc rounds = `[2]`; r3 `0.946875` vs `0.974375`; all r≥3 uncertainty ahead; gap `0.005000` | REPRODUCED |
| 21 | `(5,)` state + `(5,)` input work; `unsqueeze` is the next trap | reproduced (state zeros; cell 22 shows the broadcast) | REPRODUCED |
| 23 | `(5,)` + `(5,1)` broadcasts to `(5,5)` silently; first row five `0.389` | reproduced; no warning | REPRODUCED |
| 25 | `max()` on `complex64` raises `"max_all" … 'ComplexFloat'`; must `.abs()` first | reproduced verbatim | REPRODUCED |
| 27 | one `nan` in the state poisons state and readout MSE, no error | reproduced: all-`nan` state stays all-`nan`, prediction and MSE `nan` | REPRODUCED |
| 29 | transposing `R` turns the `80×80` Gram into a `1999×1999` solve that still returns numbers | reproduced; inverse finite, no exception | REPRODUCED |
| 31 | `0.000882` is one-step only; λ was chosen, not defaulted | reproduced (cell 47 shows λ `1e-4` failing) | REPRODUCED |
| 37 | `trajectory[i]` stores the state before step `i+1` | reproduced (`trajectory[0]` = initial state) | REPRODUCED |
| 39 | dt `0.05` fails abruptly with `nan`, no gradual degradation | reproduced: `50.4832 / 53.5555 / 61.4460 / nan` | REPRODUCED |
| 41 | reusing lesson 11.6's `t_axis` would stretch the axis to `99.95` (5× wrong) | reproduced | REPRODUCED |
| 43 | the two lobes are one continuous path | qualitative plot statement about a single integration; no numeric assertion | OK (prose) |
| 45 | errors compound exponentially; short-horizon validation is misleading | reproduced (`929×` growth over 900 steps; first >1 at 1454) | REPRODUCED |
| 47 | huge condition number + tiny λ returns a plausible-shaped but wrong readout | reproduced (MSE `61955.8047`, weights `396.00`); "average output sits near 0.5" = mean `0.4942` | REPRODUCED |
| 49 | one-step `0.028637` is not forecast quality (`15.282` rollout) | reproduced | REPRODUCED |
| 55 | adding a bias column measurably hurt (`0.232624` vs `0.240655`) | reproduced exactly | REPRODUCED |
| 57 | training loss < validation MSE signals overfitting | reproduced (`0.059581` vs `0.084202`) | REPRODUCED |
| 59 | reservoir readout beats the MLP at the same parameter scale | reproduced (`2.94×`) | REPRODUCED |
| 61 | rollout exposes compounding the one-step metric hides | reproduced (`5.665×`) | REPRODUCED |
| 63 | 82-number MLP memorises (`1.0`) but generalises worse (`0.975`) than 3-number linear (`0.985`) | reproduced | REPRODUCED |

**Total: 25/25 callouts consistent with a fresh run**; 23 carry executable assertions and all 23 reproduce, 2 are deliberate prose/plot statements.

---

## 6. Solutions executed verbatim (all 4)

| After starter | Documented expected output | Fresh execution | Verdict |
| :--- | :--- | :--- | :--- |
| cell 17 (entropy sampling) | `entropy sampling final accuracy: 0.981` / `first five rounds: [0.969, 0.981, 0.988, 0.988, 0.994]` | identical | EXACT |
| cell 33 (spectral-radius sweep) | `radius 0.1/1.1/4.0: state std 0.0168/0.1354/0.3404, fraction above 0.99 0.0000/0.0000/0.0500` | identical | EXACT |
| cell 51 (Lyapunov estimate) | `largest Lyapunov exponent estimate: 0.793` | identical; `e^{7.93} ≈ 2.8e3` growth matches the stated `≈2.8e-3` | EXACT |
| cell 65 (160-neuron reservoir) | `0.111180` / `480` | identical | EXACT |

Solution code only uses names defined by earlier cells, so all four are runnable by the reader in order.

---

## 7. Prior-round defects and the three advisories — re-verified

**1. Cell 55 (previous blocking defect — "ranges roughly symmetric about zero").** The debugger replaced the clause; the notebook now reads: *"The ranges printed in 11.7 are not symmetric about zero: `x` and `y` are roughly centred on zero (`-19.239` to `21.219` and `-25.360` to `28.948`), while `z` stays strictly positive (`0.951` to `53.555`). What matters is that the three state variables move together along the attractor, so a no-bias linear map can already absorb the offset through its weights, and on this finite sample the extra constant column just adds a little variance."*

Measured from the executed trajectory:

| Variable | Executed range | Midpoint | Midpoint as % of span | Fraction > 0 |
| :--- | :--- | ---: | ---: | ---: |
| `x` | `-19.239` … `21.219` | 0.990 | 2.4 % of 40.458 | 0.662 |
| `y` | `-25.360` … `28.948` | 1.794 | 3.3 % of 54.308 | 0.677 |
| `z` | `0.951` … `53.555` | 27.253 | **51.8 %** of 52.604 | **1.000** |

Every quoted range reproduces exactly; `x`/`y` are indeed near zero-centred, `z` is strictly positive, so "the ranges are not symmetric about zero" is **accurate**. The supporting mechanism is measured too: the training-design condition number rises from `9.678` (no bias) to `95.34` (with the constant column), which is exactly "the extra constant column just adds variance", and `z` is strongly positive (mean `25.112`, std `7.909`) so a no-bias map can absorb the offset through its weights. `(4, 3)`, `12`, `0.240655`, `9`, `0.232624` and the `Watch out` are unchanged and exact. **Prior blocking defect fixed.**

**2. Cell 47 advisory ("all hover near 0.5").** Now *"the 80 reservoir states, whose average output sits near 0.5, are highly correlated"*. Measured: mean `0.4942`, median `0.4968`, std `0.2748`, range `0.0006–0.9988`, per-neuron means `0.0682–0.9220`; only 20.5 % lie in `[0.40, 0.60]`, so the aggregate wording is now exact. Condition-number claim (`9.446e+09`) and its gotcha reproduce. **Fixed.**

**3. Cell 13 advisory ("Scored by the final model").** Now *"Scored by the uncertainty run's final model"*. Cell 12 scores **both** purchase sets with `model_unc`; `0.909` and `0.74` reproduce. **Fixed.**

**4. Cell 0 advisory (printed pages).** Now `**Printed pages:** 530–556 and 601–621`. PDF 631 is the unnumbered Chapter 14 opener; PDF 632 carries the visible footer `602 Chapter 14` (verified from the extracted page), so with the book's +30 offset PDF 631–651 ↔ printed 601–621, and PDF 560–586 ↔ printed 530–556. Exact. **Fixed.**

**5. Cell 2 runtime claim ("a few seconds more on CPU").** Verified by executing the `FAST_DEMO = False` copy: **14.9 s vs 10.0 s (+4.9 s)**, clean. Accurate.

---

## 8. PDF fidelity and originality (`dl`, PDF pages 560–586 + 631–651)

**Concepts spot-checked against the extracted slices and correct:**

| Notebook claim | PDF evidence (verified this round) |
| :--- | :--- |
| Active-learning loop: query strategy, unlabelled pool, oracle; uncertainty = least confident | PDF 560–561, §"Understanding Active Learning" |
| Book exercise **12-3** = entropy sampling; **12-4** = five-strategy comparison; small-margin note | PDF **575** (`12-3: … entropy sampling strategy …`, `12-1/12-2` also 575), PDF **576** (`12-4: Compare … random, uncertainty, small margin, large margin, and entropy … small margin sampling is often more stable`) |
| Lorenz equations + σ=10, ρ=28, β=8/3, explicit Euler (`lorenz_step`) | PDF 632–633 (Eqs. 14.1/14.2, Listing 14-1); variable meanings and butterfly effect 632–633 |
| Reservoir: `dim_reservoir = 300`, `edge_probability = 0.1`, `W_in = 2·p·(rand−0.5)`, `scaling_factor = 1.1`, `split_ratio = 0.50`, `iter_num = 10_000` | PDF 640–642 (Listings 14-8, 14-10) |
| Book's own numerically stable NumPy sigmoid | PDF **644** (Listing 14-13) |
| Book's regularisation `regularization_factor = 0.0001` | PDF 644 (Listing 14-14) — so cell 47's "the book's 10⁻⁴" is accurate |
| Cell 25: "text recommends slightly below 1 … Listing 14-10 on the same page sets `scaling_factor = 1.1`" | **PDF page 642 exactly**: `controlling the spectral radius (typically, keeping it slightly below 1)` and `scaling_factor = 1.1` — both on PDF 642. Accurate. |
| Lyapunov exercise 14-5; hyperparameter/noise exercises 14-6, 14-7 | PDF **640** (14-5), PDF **649** (14-6, 14-7) |

**Originality:** normalized 6/8/10/12-gram comparison of notebook Markdown prose (8 244 tokens, fenced code removed) against the 15 693-token sliced PDF. **Prose: 0 shared 10-grams, 0 shared 12-grams; longest shared contiguous token run = 9**, `estimate the largest lyapunov exponent of the lorenz system` — an unavoidable technical phrase, not a copied sentence. The only 8-grams are that phrase's two overlapping forms; the 6-gram overlaps are technical labels (`sigma 10 rho 28 beta 8 3`, `the edge probability and the scaling factor`, `switches between high and low values`, `train model x y x y`). 4 aligned ASCII diagrams on flow/shape changes; LaTeX balanced.

---

## 9. Ownership, offline/device, links, scratch

- **Ownership:** only `owned_files` = the notebook was written (QA refreshed outputs at 18:31 Z). The debugger/author windows (18:14–18:28 Z) show no `src/`, `tests/`, `__init__.py`, `PROGRESS.md`, `pyproject.toml`, `INTERFACES.md`, `CURRICULUM.md`, or `scripts/` edit; the only recent repo-wide changes in that wall-clock span belong to other tasks (`m03_02`, `m05_02`, `m09_01`) and to the integrator (`PROGRESS.md` 18:07 Z) / orchestrator (`STYLE_GUIDE.md` 18:13:50 Z, 20 s before the debugger claimed). No git commands used.
- **Books:** `books/` mtimes 2026-12-11 19:12 and 2026-12-12 13:13 — untouched.
- **Scratch:** `artifacts/tmp/` contains only `m05_02_lstm_seq2seq` and `m09_01_rl_qlearning` (other tasks); **no `artifacts/tmp/m11_02_active_reservoir/`**. QA's temporary full-config copy and dumps live outside the repo.
- **Offline:** no network/API tokens in any code cell; all data is synthesised in-cell (blobs, sine, Lorenz). No file I/O at all; no fixture/download needed.
- **Device:** `set_seed(123)` before any tensor; `DEVICE = get_device()` printed as `cpu`; 7 explicit `torch.manual_seed`; reservoir uses a local `torch.Generator` so it is independent of earlier draws; no hardcoded `.cuda()`.
- **Links:** 12/12 relative links resolve (`../01_learning/…`, `../part0_pytorch_foundations/…`, `../02_training/…`, `../05_sequences/m05_01_rnn_sequences.ipynb`).
- **Metadata:** `nbformat 4.5`; title/module/source/topic, printed+PDF page line, prerequisites, lesson list, new-feature table, and previously-learned-features list are all present in cell 0.

---

## 10. Non-blocking advisories (not part of the verdict)

1. **Cell 7 gotcha — "move that line, and every accuracy in this lesson changes".** The mechanism reproduces: swapping the blob seed changes all ten-seed curve points, the round-2 values, the full-training accuracy and (for seed 1) the fresh-test accuracy. But the universal quantifier is loose — the 2-label seed accuracy stays `0.969` (155/160) for both alternative blob seeds, and one alternative seed leaves the fresh-test accuracy at `0.985`. No stdout is contradicted (the printed run is seed-0 only), so this is a wording nicety: "almost every accuracy" would be exact.
2. **Cell 5 body — "the margin version is the one used later for multiclass problems".** The notebook's own `query_uncertainty` uses the max-probability rule and no multiclass experiment follows in this notebook; the sentence is about general practice (the book's 12-4 comparison), not about a later cell. "the one you would use for multiclass problems" would remove the ambiguity. No number or executed output is affected.
3. **Cell 43's `Watch out` is a qualitative phase-space statement** ("the two lobes are one continuous path"). It is true for a single Lorenz integration and is a plot-reading claim, so it is acceptable under rubric 5; no numeric assertion is made.

None of these touch executed output, runtime, required lessons, gap APIs, anatomy, offline behaviour, or ownership, so they do not block integration.

---

## VERDICT: PASS

- **10-point rubric:** **10 PASS / 0 FAIL**. The single blocking defect of the previous round (cell 55's false range-symmetry sentence) is fixed and now reproduces exactly against the executed `x`/`y`/`z` ranges; the three advisories (cells 47, 13, 0) are also fixed and verified.
- **Measured runtime:** **10.0 s** (`nb_tool execute --device cpu --timeout 60`), wall 11.1 s, 0 tracebacks; faithful `FAST_DEMO = False` branch runs clean in **14.9 s**.
- **Evidence base:** 29/29 code cells byte-identical on independent replay, 30+ quoted-number checks all exact (including `(4,3)`, `12`, `0.240655`, `9`, `0.232624`, `9.45e+09` and the `x`/`y`/`z` ranges), 25/25 gotcha callouts consistent (23 executable, all reproduced), 4/4 solutions exact, 12/12 links resolve, PDF fidelity on 12 concepts (including the corrected p. 642 quote and PDF 632 = printed 602), originality clean (0 shared prose 10-grams), ownership/scratch/offline/device audits clean.
- **Transition:** `in_review → ready_to_integrate` requested below with duration 10.0 s.

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m11_02_active_reservoir` | **PASS** | Markdown cells [0, 7, 57] only (3 of 68) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | Non-blocking: the prerequisite bullet also adds a link to M1.1 §1.2 `From logits to probabilities with the sigmoid` for `torch.sigmoid`; that heading exists in `m01_01_neuron_classification.ipynb` and the label matches it, so the link is accurate even though §1.2 is outside the §1.0/§1.3 labels named in the migration checks. |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 11_electives/m11_02_active_reservoir.ipynb --require-executed` → PASS.
- Rewrites: 5 `part0` links rewritten into 6 owner links, all to `../01_learning/m01_01_neuron_classification.ipynb`: `05_neural_networks.ipynb` → §1.3 and §1.2; `02_tensors.ipynb` → §1.0; labels `1.3 Loss, gradients, and the first learning step` (cells 0, 57), `1.2 From logits to probabilities with the sigmoid` (cell 0), `1.0 Tensors, computation graphs, and gradients` (cell 7), `nn.Linear`, `torch.randn`.
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `nn.Linear` (owner `m01_01_neuron_classification`) reminder + link at cells 0 and 57; `torch.randn` (owner `m01_01_neuron_classification`) reminder + link at cells 0 and 7.
- Preservation: Pre-existing links `Regression with mini-batches` → `../01_learning/m01_03_regression_batches.ipynb`, `torch.sigmoid` → `../01_learning/m01_01_neuron_classification.ipynb`, `Your first neuron` → `../01_learning/m01_01_neuron_classification.ipynb`, `Optimizers`/`torch.linalg.lstsq` → `../02_training/m02_01_optimizers.ipynb`, and `m05_01` preserved.
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
