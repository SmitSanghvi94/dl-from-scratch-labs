# QA Review — `m09_07_grpo_stabilization` (attempt 3, independent)

**Task:** M9.7 Stabilizing GRPO (`09_reasoning_rl/m09_07_grpo_stabilization.ipynb`)
**Promoted module:** `src/from_scratch_lib/book2/grpo_stable.py` · **Test:** `tests/book2/test_grpo_stable.py`
**Reviewer:** `qa-m09-07-final` (fresh; `author_history[-1] = author-recheck-m09-07`)
**Date:** 2026-12-14 · **Device:** CPU (`LLM_LAB_DEVICE=cpu`) · **Author attempt:** 3/3
**Context:** after debugger `dbg-m09-07-1` unified the KL ratio convention and `author-recheck-m09-07` re-executed.

**VERDICT: PASS** — 10/10 rubric rows PASS.

---

## 1. Mechanical results

| Command | Result |
| :--- | :--- |
| `nb_tool.py execute --device cpu --timeout 60` | **PASS — 9.4 s** (nb_tool; wall clock 10.66 s). Repeat run **10.3 s**. Both < 60 s. |
| `nb_tool.py validate --require-executed` | **PASS** — `kernel=llm-reasoning-lab, code=38, cells=89` |
| `nb_tool.py stats --json` | snapshot below |
| `nb_tool.py read-outputs` | 38/38 code cells executed, **0 tracebacks, 0 errors** |
| `ruff check src/from_scratch_lib/book2/grpo_stable.py tests/book2/test_grpo_stable.py` | **PASS** — "All checks passed!" |
| `pytest tests/book2/test_grpo_stable.py -q` | **PASS — 29 passed** |
| Determinism (two full executions, content-normalised) | **IDENTICAL** — 9 884 content characters, every quoted number/shape reproduces |
| `artifacts/tmp/m09_07_grpo_stabilization/` | absent (clean); only an unrelated `m07_08_lora` dir exists under `artifacts/tmp/` |

`stats` snapshot:

```json
{
  "total_cells": 89, "markdown_cells": 51, "code_cells": 38,
  "markdown_words": 12440, "avg_words_nontrivial_markdown": 243.9,
  "details_blocks": 5, "starter_code_cells": 4, "executed_code_cells": 38,
  "tracebacks": 0, "has_fast_demo": true, "stub_markers": [],
  "path": "09_reasoning_rl\\m09_07_grpo_stabilization.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

## 2. Ten-point rubric

| # | Check | Verdict | Evidence |
| ---: | :--- | :--- | :--- |
| 1 | nbformat v4 schema, kernel, no JSON corruption | **PASS** | `validate` → `kernel=llm-reasoning-lab, code=38, cells=89` |
| 2 | Clean top-to-bottom CPU run, 0 tracebacks, < 60 s | **PASS** | 9.4 s / 10.3 s; 0 error outputs; two executions content-identical |
| 3 | All `required_lessons` present, full depth, no stubs, no >40-line wall | **PASS** | 9.26 cell 17, 9.27 cell 38, 9.28 cell 52, 9.29 cell 67; 12 440 MD words; 243.9 w/cell; max code cell **37** lines; `stub_markers: []` |
| 4 | `owned_gap_apis` JIT micro-lessons before use; `referenced_gap_apis` reminder + working link | **PASS** | entropy JIT cells 22–28; KL-estimation JIT cells 53–59; `torch.clamp`/`.detach` reminders cell 38, `clip_grad_norm_` cell 67; 7/7 link targets resolve and the owner notebooks contain the APIs |
| 5 | Accurate walkthroughs; executed-behaviour claims match stdout; reproducing gotchas | **PASS** | **unified `r = π_ref/π_θ` convention now holds across cells 53/56/57/58/59/60/61 and the module**; every ratio/gradient gotcha re-run and reproduced (§3–§4); all 4 `<details>` solutions reproduce exactly |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter + `<details>` | **PASS** | 4/4 lessons: cells 35–37, 49–51, 64–66, 80–82; exactly 4 starter stubs (36, 50, 65, 81) |
| 7 | Original prose, ASCII diagrams, balanced renderable LaTeX | **PASS** | 5 shape/flow diagrams (cells 2, 17, 38, 52, 67); `$`/`$$` balanced in all 51 markdown cells; spot-checked `b2` PDF pp. 250–251, 270–272, 276–283 — coverage faithful, wording fresh |
| 8 | `get_artifacts_dir()`, `get_device()`, `FAST_DEMO=True` + faithful `else:` | **PASS** | setup cell 1; fixtures under `artifacts/fixtures/m09_07_grpo_stabilization/`; `else:` keeps all 12 keys with the book's Qwen3-0.6B / 12k-MATH sizes; fully offline |
| 9 | Ownership, module/`INTERFACES.md` match, ruff+pytest, wrap-up check | **PASS** | signature/`train_step`/`state_dict`, 9 `METRIC_KEYS` match; cell 84 asserts 9 metrics + parameter equality, cell 85 now walks that output; ruff green; 29 tests pass |
| 10 | `books/` + governance untouched; tmp cleaned | **PASS** | `books/…Reasoning Model….pdf` mtime 2026-12-11; AGENTS/STYLE/CURRICULUM/pyproject/uv.lock mtime 2026-12-12; task scratch dir absent (only the notebook's outputs were refreshed by QA) |

## 3. Focus audit — the attempt-2 fail driver is genuinely fixed

Attempt 2 failed rubric 5 because cell 57 read `r` in the **inverted** convention while cells 56/58/60 and the module used `r = π_ref/π_θ`. The debugger rewrote the prose and added an executed derivative row; the author recheck re-ran. I re-audited the whole 9.28 chain **independently** (standalone re-implementation, CPU).

Cell 53 now defines one convention for the page and mirrors it in code:

> `r = π_ref(a)/π_θ(a) = e^δ`, `δ = log π_ref − log π_θ`; k1 = **`−log r = −δ`** (unbiased), k3 = `r − 1 − log r`.

Cell 56 now **executes** the derivative the walkthrough quotes, and it appears in stdout exactly as claimed:

```text
ratio        : tensor([1.0000e-02, 2.0000e-01, 5.0000e-01, 1.0000e+00, 2.0000e+00, 5.0000e+00,
        2.0000e+01])
log ratio    : tensor([-4.6052, -1.6094, -0.6931,  0.0000,  0.6931,  1.6094,  2.9957])
r - 1 - log r: tensor([ 3.6152,  0.8094,  0.1931,  0.0000,  0.3069,  2.3906, 16.0043])
any negative?  False
1 - r (grad) : tensor([  0.9900,   0.8000,   0.5000,   0.0000,  -1.0000,  -4.0000, -19.0000])
```

Independent re-run of the grid and of the two claims cell 57 makes:

| Claim (cell 57) | Independent re-measurement | Verdict |
| :--- | :--- | :--- |
| `r = 0.01` ⇒ current policy **100× more** confident | `π_θ/π_ref = 1/0.01 = 100.0` | **reproduces** |
| `r = 20` ⇒ current policy **20× less** confident | `π_θ/π_ref = 1/20 = 0.05` | **reproduces** |
| at `r = 0.01` gradient `+0.99`, a step at `lr = 0.1` **lowers** `log p_cur` by `0.099` | `1 − r = +0.9900`; `Δlog p_cur = −0.0990` | **reproduces** |
| at `r = 20` gradient `−19`, a step **raises** it by `1.9` | `1 − r = −19.0000`; `Δlog p_cur = +1.9000` | **reproduces** |
| "Both directions shrink the ratio toward 1" | `r=0.01 → r_new=0.0110` (\|r−1\| 0.9900→0.9890); `r=20 → r_new=2.9914` (\|r−1\| 19.0→1.99) | **reproduces** |
| k1 = `−log r` | `E_{π_θ}[log r] = −0.200777 = −D_KL(π_θ‖π_ref)` ⇒ `−E[log r] = D_KL` | **reproduces** |

Cell 58/59 and cell 60/61 match the same convention, re-run independently:

```text
naive at the reference: value 0.0 | grad wrt log p tensor([1.])
k3 at the reference   : value 0.0 | grad wrt log p tensor([-0.])
k3 when the policy is two nats low: value 4.3891 | grad wrt log p -6.3891
naive when the policy is two nats low: -2.0
```

`δ = 2 ⇒ r = e² = 7.3891`, `1 − r = −6.3891` ✓. For cell 60/61: `δ = 0.20 ⇒ r = e^{0.2} = 1.2214 > 1` (reference more confident, as announced), `k3 = 0.0214`, penalty at `kl_coef 0.05 = 0.0011`, seven-token sum `0.1498`, doubled `0.2996` ✓. The module uses the **identical** convention: `ref_delta = reference − current`, `per_token_kl = ref_delta.exp() − ref_delta − 1`; an independent check shows the module's KL increment equals `0.05 × k3 = 0.001070` exactly.

The failed direction label ("pushes … *down*") and the inverted "hundredth/twenty times" readings are gone: a stale-phrase scan for `nine-position`, `two-digit`, `hundredth of the reference`, `twenty times more confident` returns **0 hits**. The two attempt-2 advisories are fixed too (cell 14 now "twelve-position"; cell 2 now "eight two-operand addition problems with single-digit operands").

## 4. Every other gotcha and quoted number re-run

All are demonstrated by executed cells; the sensitive ones were re-derived independently.

- **clamp bounds (cell 41/42):** `clamp(1.0, 1.2, 0.8) → 0.8`, `clamp(-5.0, 0.8, 1.2) → 0.8`; mechanism `min(max(x,lo),hi)` reproduces. `clip_eps=10` window `[-9, 11]`: `20.0855 → 11.0`, `0.1353` untouched because the lower bound `−9` is unreachable ✓; `1.2214 > 1.2` so it *is* clipped at eps 0.2 ✓.
- **entropy underflow (cell 25/26):** `exp(−200)=1.4e−87` < smallest float32 `1.4e−45` ⇒ six probabilities exactly `0.0`, `log` = `−inf`, entropy `nan`; `log_softmax` path `−0.0` ✓.
- **degenerate group (cell 20/21):** `std([0.5]) = nan` (+ the quoted `UserWarning` about degrees of freedom), unfloored z-score all `nan`; both unanimous groups give four `0.0` advantages ✓.
- **silent broadcast (cell 43/44):** correct call `loss −0.1299`, `clip 0.75`, `approx KL 4.3106`; `(1,4)` row broadcast `8.4735` — all reproduced from the literal tensors ✓.
- **clipped-branch gradient (cell 45/46):** `tensor([0.0000, 0.7500])` ✓.
- **diagnostics (cell 47/48):** `23/28 = 0.8214 → 0.821`, `loss 0.0683`, `approx KL 2.6167` ✓.
- **twenty-one checks on counts/ratios:** `5+7 = 12` scored positions (cell 14), `synthetic [0.9069]` gives `22.45 % → 22.5 %` (cell 28), `reward totals 1.10 / 0.10`, factor `11` (cell 71), `vocabulary 19`, `TOKENS[7] == '\boxed{'`, digit `7 → 16` (cell 6), `5,731` parameters (cell 8), `log(19)=2.944 < 3.0261` (cell 10), completion lengths `[7,7,7,7]` (cell 16) — all match stdout.
- **`clip_eps` guard (cell 87):** reproduced through the promoted constructor — `clip_eps must satisfy 0 <= clip_eps < 1, got 1.0` and `clip_eps must be at least 0.0, got -0.1`.
- **solution blocks:** replaying the notebook in-process then executing each `<details>` snippet reproduces **all four** quoted outputs byte-for-byte (cells 37, 51, 66, 82), with **0** cell exceptions in the replay (cell 88 has no code and is the exercises block).

## 5. Depth, anatomy, gap APIs, links, module

- **Lessons:** 9.26 has 8 code cycles (18, 20, 23, 25, 27, 29, 31, 33) plus the entropy JIT; 9.27 has 5 (39, 41, 43, 45, 47); 9.28 has 5 (54, 56, 58, 60, 62) plus the KL JIT; 9.29 has 5 (68, 70, 72, 74, 76, 78). No lesson is a rushed tail.
- **Anatomy:** cell 0 header (`# 9.7 — Stabilizing GRPO`, **Module M9**, source `b2`, **Printed pages 225–266 · PDF pages 250–291**, prerequisites, lesson list, new-feature table, previously-learned links) → cell 1 setup (`set_seed(123)`, `DEVICE = get_device()`, prints torch/device, `FAST_DEMO = True`, full `else:` config) → 4 lesson cycles → wrap-up cell 88.
- **ASCII diagrams:** 5, all on shape/flow changes (rollout pipeline cell 2; reward→advantage→loss cell 17; ratio/clip table cell 38; frozen-reference k3 flow cell 52; reward→backprop→grad-clip flow cell 67).
- **Gap APIs:** both owned APIs get a titled micro-lesson with toy tensors *before* production use — entropy at cells 22–28 (uniform/toy/confident rows, Monte-Carlo check, 22.5 % variance lesson) before cell 33 consumes it; KL estimation at cells 53–59 before cell 60/72 consume it. The three referenced APIs each get a one-line reminder + link, and I confirmed the owner notebooks really teach them (`torch.clamp` 14 hits in `m09_06_grpo.ipynb`, `clip_grad_norm_` 21 hits in `m02_04_schedules_debugging.ipynb`, `.detach` 5 hits in `m01_01_neuron_classification.ipynb`).
- **Links:** 11 link instances / 7 distinct targets, **all resolve** on disk; no absolute paths, no `sys.path`, no `os.chdir`, no `.cuda()`.
- **Module check (cell 84–85):** the module is imported after the inline build and both trainers run from the same seeded weights on the same problem; the executed table is identical in both columns (`loss −0.003874`, `reward_mean 0.600000`, … `grad_norm 0.524029`), `state_dict keys ['config','history','optimizer','policy','reference','step']`, `step after one : 1`, `library check: OK`. Cell 85 now quotes and reads that table. `METRIC_KEYS` in the module equals the notebook's nine keys; `GRPOTrainer(policy, ref_policy, optimizer, verifier, cfg)` and the eight cfg keys match `INTERFACES.md`.

## 6. Book fidelity and originality spot-check

- Header page mapping is correct: `b2` physical PDF **250** is printed **225** (chapter 7 opening) and PDF **291** is printed **266** (offset +25), matching the header.
- The worked example in cell 39 is **faithful** to the book: book PDF 270 lists old logprobs `-10.9243, -20.3546, -14.6130, -23.3677` and new logprobs `-7.9243, -20.1546, -16.6130, -23.3677` with ratios `20.0855, 1.2214, 0.1353, 1.0000` and clipped `11.0000, 1.2214, 0.1353, 1.0000` — the notebook reproduces exactly those and then adds its own diagnostics.
- The 9.28 narrative mirrors the book's actual finding (PDF 280–281: the simplified `mean(new − ref)` surrogate is not length-normalised, and once rewards collapse it keeps pushing the sampled tokens down, raising entropy) but every sentence, analogy ("a leash", "a slow leak"), diagram and exercise is freshly written. No verbatim passages were found on the spot-checked pages.
- Four lessons map onto the chapter's four themes in order (health metrics → clipped ratios → KL → format reward), which matches the chapter overview.

## 7. Ownership, scratch, and advisory observations

- No notebook prose/code, `src/`, `tests/` or governance file was edited by QA; only the notebook's outputs were refreshed by executing it. No git operations.
- `artifacts/tmp/m09_07_grpo_stabilization/` does not exist; the only `artifacts/tmp` entry is another task's `m07_08_lora`. Fixtures live under `artifacts/fixtures/m09_07_grpo_stabilization/`.
- **Observation (not a defect):** `INTERFACES.md` mtime moved at 16:03 while this review ran; that is concurrent activity from another task (`m07_08_lora` files changed in the same minute), not this task. I re-read the `book2/grpo_stable.py` entry afterwards and it still matches the module exactly.
- Cosmetic only: `cell 47`'s label prints "active tokens capped" for a count that cell 48 correctly reads as tokens *outside* the window (the number, `23 of 28`, is right); multi-line `print()` outputs are sometimes quoted on one line while Jupyter wraps the tensor. No numbers, shapes or dtypes are affected.

## 8. Conclusion

The attempt-2 rubric-5 contradiction is resolved at its root: **one** ratio convention (`r = π_ref/π_θ`) now holds across cells 53, 56, 57, 58, 59, 60, 61 and the promoted module, the derivative is produced by executed code rather than asserted, and every quoted number, gradient direction and gotcha reproduces on CPU. Execution, validation, determinism, depth, lessons, anatomy, gap APIs, links, `FAST_DEMO` path, module/test parity and ownership all pass.

**VERDICT: PASS** → transitioning to `ready_to_integrate`.

---

*Report written by `qa-m09-07-final`, a fresh reviewer for attempt 3. Notebook outputs were refreshed by executing the notebook (QA-permitted); no prose/code/src/tests/governance files were edited and no git operations were performed.*

---

## Appendix — prior rounds (superseded, retained for provenance)

**Attempt 2 (`qa-m09-07`) failed rubric 5 only.** Its report found that cell 57 read
`r` in the inverted convention (`r = pi_theta/pi_ref`) while cells 56/58/60 and the
module used `r = pi_ref/pi_theta`, so the two ratio readings and the `> **Watch out:**`
gradient gotcha were the mirror image of the executed gradient in cell 58; cell 53's
`k1` row was also written as `log r` instead of `-log r`. Its advisories (cell 14
"nine-position", cell 2 "two-digit", a missing walkthrough after the library-check
cell) were all fixed as well. Rubric rows 1-4 and 6-10 passed in attempt 2.

**Attempt 1 (`author-m09-07`)** failed mid-task and was requeued by the lead; **attempt 2**
(`author-m09-07-2`) produced the notebook audited above.

### Debugger fix (verbatim from `dbg-m09-07-1`)

**Debugger:** `dbg-m09-07-1` · **Date:** 2026-12-14 · **Route:** `blocked` → `debugging` (claimed) → `queued` · **Scope:** notebook only; `grpo_stable.py` / test untouched.

### Root cause

The 9.28 micro-lesson ran **two conventions at once**. The executed code (cells 56/58/60), the promoted module (`delta = log p_ref - log p_cur`), cell 53's definition `r = π_ref/π_θ`, and the executed gradients quoted by cells 58/59/61 all use **`r = π_ref(a)/π_θ(a)`**, and under that convention every executable claim in the lesson is correct. Cell 57 was written in the inverted convention **`r = π_θ/π_ref`**, so its two ratio readings and its `> **Watch out:**` gradient gotcha were the mirror image of what the code actually does. Cell 53's `k1` row was the one genuine sign slip: with `r = π_ref/π_θ` and tokens sampled from `π_θ`, `E[log r] = -D_KL(π_θ‖π_ref)`, so unbiased `k1` is **`-log r`**, not `log r`.

The fix keeps the convention already shared by the code, the module and cells 58/59/61 — flipping it would have required changing the module and every executed KL number — and rewrites the prose to match it. That is the option QA's report §6 item 1–3 recommended.

### Measured evidence (fresh CPU execution)

New executed grid row in cell 56, `1 - r = d(k3)/d log p_cur`:

```text
ratio        : tensor([1.0000e-02, 2.0000e-01, 5.0000e-01, 1.0000e+00, 2.0000e+00, 5.0000e+00,
        2.0000e+01])
log ratio    : tensor([-4.6052, -1.6094, -0.6931,  0.0000,  0.6931,  1.6094,  2.9957])
r - 1 - log r: tensor([ 3.6152,  0.8094,  0.1931,  0.0000,  0.3069,  2.3906, 16.0043])
any negative?  False
1 - r (grad) : tensor([  0.9900,   0.8000,   0.5000,   0.0000,  -1.0000,  -4.0000, -19.0000])
```

- `r = 0.01` ⇒ `π_θ = 100·π_ref` (current policy **100× more** confident); gradient `+0.99` ⇒ a step at `lr = 0.1` lowers `log p_cur` by `0.099` (down, toward the reference).
- `r = 20` ⇒ `π_θ = 0.05·π_ref` (current policy **20× less** confident); gradient `1 - 20 = -19` ⇒ a step raises `log p_cur` by `1.9` (up, toward the reference).
- Cell 58 still executes `k3 when the policy is two nats low: value 4.3891 | grad wrt log p -6.3891`; with `δ = 2`, `r = e² = 7.3891` and `1 - r = -6.3891`, so cells 58/59 agree with the grid.
- Cell 60 still executes `per-token KL estimate : 0.0214` / `0.0011`; with `δ = 0.20`, `r = e^{0.2} = 1.2214 > 1` and `r - 1 - 0.2 = 0.0214`, so cell 61 now states the convention explicitly.

### Cells changed (all in the owned notebook; indices are post-fix)

| Cell | Change |
| ---: | :--- |
| 2 | "eight two-digit addition problems" → "eight two-operand addition problems with single-digit operands" (fixture operands are digits 1–6; cell 3 stdout `['6', '7', '8']`). |
| 14 | "nine-position sequence" → "twelve-position sequence" (5 prompt + 7 completion ids = 12; 7 completion positions scored). |
| 53 | States one convention explicitly: `r = π_ref(a)/π_θ(a) = e^δ`, `δ = log π_ref - log π_θ`; `k1` row corrected to `-log r = -δ` with the `E[log r] = -D_KL(π_θ‖π_ref) ≤ 0` justification; `k3` row unchanged (it was correct). |
| 56 | Adds an executed `1 - r (grad)` row so the derivative quoted in cell 57 is produced by code, not asserted. |
| 57 | Every ratio re-read under the stated convention: `r = 0.01` ⇒ current **100× more** confident; `r = 20` ⇒ current **20× less** confident; `log ratio` row labelled `-k1`; gotcha rewritten: gradient is `1 - r`, a step *lowers* `log p_cur` at `r = 0.01` and *raises* it at `r = 20`, both toward the reference. |
| 59 | Ties its executed `-6.3891` gradient to `r = e² = 7.3891` and to the grid's `1 - r` row (no executed number changed). |
| 61 | Adds `r = e^{0.2} = 1.2214 > 1` so the simulated-reference example follows the same convention (no executed number changed). |
| 85 (new) | Short walkthrough after the cell-84 library check, quoting its executed stdout (9-metric table, `state_dict keys`, `step after one   : 1`, `library check: OK`) and reading it. The two old cells after it are now 86 (`### The configuration guard`) and 87 (`clip_eps` guard code), with wrap-up at 88. |

No change was needed in `src/from_scratch_lib/book2/grpo_stable.py` or `tests/book2/test_grpo_stable.py`: the module already documents `delta = log p_ref - log p_cur` — the same `r = π_ref/π_θ` convention — and computes `exp(delta) - delta - 1`, matching cells 56/58/60.

### Verification (fresh, CPU)

| Check | Result |
| :--- | :--- |
| `nb_tool.py execute --device cpu --timeout 60` | **PASS — 10.6 s** (repeat runs 10.2 s / 11.8 s / 13.6 s; wall clock 11.4–13.1 s, all < 60 s) |
| `nb_tool.py validate --require-executed` | **PASS** — `kernel=llm-reasoning-lab, code=38, cells=89` |
| `nb_tool.py read-outputs` | 38/38 code cells executed, **0 tracebacks / 0 errors** |
| Determinism (two consecutive executions) | identical after normalising `ipykernel_<pid>` paths and whitespace; every quoted number/shape reproduces (only the already-documented cosmetic print-wrap of one tensor differs) |
| `ruff check src/from_scratch_lib/book2/grpo_stable.py tests/book2/test_grpo_stable.py` | **PASS** — "All checks passed!" |
| `pytest tests/book2/test_grpo_stable.py -q` | **PASS — 29 passed** |
| LaTeX / stale-prose scan | `$` balanced in every markdown cell; no "nine-position", "two-digit", "hundredth of the reference" or inverted-convention phrasing left |
| Longest code cell | 37 lines (< 40) |
| `artifacts/tmp/m09_07_grpo_stabilization/` | scratch removed before transition |

`stats` snapshot after the fix:

```json
{
  "total_cells": 89, "markdown_cells": 51, "code_cells": 38,
  "markdown_words": 12440, "avg_words_nontrivial_markdown": 243.9,
  "details_blocks": 5, "starter_code_cells": 4, "executed_code_cells": 38,
  "tracebacks": 0, "has_fast_demo": true, "stub_markers": [],
  "path": "09_reasoning_rl\\m09_07_grpo_stabilization.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

**Verdict:** the rubric-5 contradiction is resolved at its root — one ratio convention now holds across cells 53/56/57/58/59/60/61 and the module — and all three advisories (cells 2, 14, 84/wrap-up) are fixed. Execution, validation, determinism, ruff and pytest are green. Transitioned `debugging → queued` with `--bump-max-attempts 1` for a fresh author/QA recheck.

---

*Debugger note written by `dbg-m09-07-1`. Only `09_reasoning_rl/m09_07_grpo_stabilization.ipynb`, this report and per-task scratch were touched. No git operations.*
