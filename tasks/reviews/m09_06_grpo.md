# QA Review — M9.6 RLVR with GRPO (`m09_06_grpo`)

| Field | Value |
| :--- | :--- |
| Task | `m09_06_grpo` — M9.6 RLVR with GRPO |
| Reviewer | `qa-wf28-m09_06_grpo` (independent; `author_history[-1] = author-wf28-m09_06_grpo`) |
| Claim | `review → in_review`, 2026-12-14T08:04:43Z |
| Notebook | `09_reasoning_rl/m09_06_grpo.ipynb` (72 cells: 44 Markdown / 28 code) |
| Promoted module | `src/from_scratch_lib/book2/grpo.py` |
| Test | `tests/book2/test_grpo.py` |
| Runtime (default `FAST_DEMO=True` path) | **9.2 s** notebook / **10.4 s** wall (`execute --device cpu --timeout 60`) |
| Runtime (`FAST_DEMO=False` path) | **14.1 s** wall, **0 tracebacks**, 50/50 steps executed |
| Rubric score | **10 / 10 PASS** |
| Verdict | **VERDICT: PASS** — both prior blockers cleared; advisories only |

**Rubric-5 scope used.** Blocking = a claim about executed behaviour/output (including a gotcha) that
contradicts stdout or does not reproduce. Prose page citations, character/line counts and provenance
wording are advisory (STYLE_GUIDE §10). Two incomplete shortcut quotations are therefore advisory
(A1–A2); every claim about executed behaviour reproduces, including the previously blocking
`FAST_DEMO=False` promise in cell [2].

**Regression status vs. the previous review (`qa-wf27`).** Both blocking fixes are implemented and
independently re-verified: cell [52] now derives the padding width from the data
(`wide_width = completion_ids.shape[1] + 2`), and cell [2] now states exactly what the `else:` branch
does. Advisories A1–A4, A6 and A7 from the prior report are also corrected in the prose. A5 (cell [12]
length) remains and is re-filed below as advisory.

---

## 1. Mechanical checks (all run fresh by QA)

| Check | Command | Result |
| :--- | :--- | :--- |
| Claim | `task_ctl.py claim --role qa --agent qa-wf28-m09_06_grpo --task-id m09_06_grpo --json` | claimed, `review → in_review` |
| Execute | `nb_tool.py execute 09_reasoning_rl/m09_06_grpo.ipynb --device cpu --timeout 60` | exit 0, **9.2 s** notebook, **10.4 s** wall, 28/28 code cells, 0 tracebacks |
| Validate | `nb_tool.py validate … --require-executed` | `PASS 09_reasoning_rl\m09_06_grpo.ipynb (kernel=llm-reasoning-lab, code=28, cells=72)` |
| Stats | `nb_tool.py stats … --json` | see below |
| Outputs | `nb_tool.py read-outputs …` | quoted in §4/§5 |
| Module lint | `ruff check src/from_scratch_lib/book2/grpo.py tests/book2/test_grpo.py` | `All checks passed!` (exit 0) |
| Module tests | `pytest tests/book2/test_grpo.py -q` | **27 passed** (exit 0) |
| `FAST_DEMO=False` | in-memory `NotebookClient` (`allow_errors=False`; no notebook edit persisted) | **14.1 s, exit clean, 0 tracebacks, 50 steps** |
| Scratch | `artifacts/tmp/m09_06_grpo/` | absent (only other tasks' dirs present) |

`stats --json` snapshot (after QA refresh):

```json
{
  "total_cells": 72,
  "markdown_cells": 44,
  "code_cells": 28,
  "markdown_words": 10556,
  "avg_words_nontrivial_markdown": 239.9,
  "details_blocks": 6,
  "starter_code_cells": 5,
  "executed_code_cells": 28,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "09_reasoning_rl\\m09_06_grpo.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

Determinism: the default path was executed twice (nb_tool refresh and a fresh-namespace replay used for
the `<details>` solutions); the sampled group, rewards, advantages, the twelve step rows and the
`p(correct)` measurements were identical both times, so the quoted numbers are stable across runs.

---

## 2. The 10-point rubric

| # | Check | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` PASS; kernel `llm-reasoning-lab`; all 72 cells parse; 28/28 code cells carry outputs; no missing-output cell |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s when `requires_fast_demo` | **PASS** | 9.2 s notebook / 10.4 s wall, exit 0, `tracebacks: 0`, 28/28 executed on the default `FAST_DEMO=True` path |
| 3 | Every `required_lessons` present, incremental depth, no rushed tail, no stubs, no >40-line undigested wall | **PASS** | Headings verbatim: [2] `## 9.21 RL for LLMs and verifiable rewards`, [11] `## 9.22 Group rollouts`, [25] `## 9.23 Rewards and advantages`, [34] `## 9.24 The GRPO loss`, [59] `## 9.25 The GRPO training loop`. Markdown words per lesson **1472 / 1908 / 1275 / 3355 / 1546** (total 10556; 5-lesson floor 2000); producing code cells **3 / 6 / 3 / 10 / 4** (floor 2). `stub_markers: []`; 20 `> **Watch out:**`; 6 `<details>`; exactly 5 starter cells. Cell [12] is 40 non-blank lines (at the 40 ceiling, not over) and is digested by [13] — advisory A1 |
| 4 | Every `owned_gap_apis` toy JIT micro-lesson before production use; every `referenced_gap_apis` reminder + working link | **PASS** | Owned, all before first production use: **GRPO** md [5] → toy [6] → walkthrough [7] (production [50]); **group advantage** [26] → toy [27] → [28] (before [29]); **`torch.clamp`** [35] → toy [36] → [37] (before [44]/[50]); **`torch.min`** [38] → toy [39] → [40] (before [44]/[50]); **clipped policy ratio** [41] → toy [42] → [43] (before [44]/[48]). Referenced: `F.log_softmax` reminder [0] + [49], `.detach` [0] + [63], `sympy` [0] + [4]; **12/12 relative links resolve on disk**, including `m09_08_distillation.ipynb`, `../06_transformers/m06_06_qwen3_model.ipynb`, `../part0_pytorch_foundations/04_autograd.ipynb` |
| 5 | Walkthroughs accurate; claims about executed behaviour/output match stdout; concrete reproducing gotcha | **PASS** | 184 quoted candidate lines checked against refreshed stdout: **every actual-stdout line matches verbatim** (147/147); the 37 non-matches are ASCII diagrams ([5], [25], [26], [59], [63]) and the six `<details>` expected-output blocks, all re-executed byte-exact in a fresh namespace. **20/20 gotchas reproduce** (§5). **Prior blocker cleared:** [2] now promises "That configuration executes end to end… all fifty steps print `reward_avg=0.000`, and the greedy answer stays `3555<eos>` before and after training" — independently reproduced in full (§6) |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` | **PASS** | [8] KT+Try it → [9] starter → [10] solution; [22] → [23] → [24]; [31] → [32] → [33]; [56] → [57] → [58]; [66] → [67] → [68]; wrap-up [69] → [70] library check → [71] wrap-up incl. a `<details>` book-style exercise |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | vs `b2` pp. 204–249 (14,564 words): **0 shared 10-grams, 0 shared 12-grams**; 2 incidental 8-grams of 9,579 (`"is correct but not boxed and 0 0"`, from the format-reward spec). Diagrams at [2] prompt→verifier loop, [5] signed-advantage flow, [11] group-of-rollouts tree + prompt flow, [25] reward→z-score flow, [34] `[0.8, 1.2]` clip band, [59] eight-stage loop, [63] stage table. LaTeX only in [34]: 4 `$$` (2 display equations) and 6 single `$` = 14 `$` total, even parity. Factual spot-check: PDF p.215 (fig. 6.9) prints exactly `1.0 1.0 0.0 0.0 / 0.8659 … / -7.9243 -20.1546 -16.6130 -23.3677 / -2.5764`, and the PDF advantage code is `(rewards - rewards.mean()) / (rewards.std() + 1e-4)` — both match [6] and [27] |
| 8 | Artifact I/O uses `get_artifacts_dir()`; device uses `get_device()`; `FAST_DEMO = True` and faithful `else:` both valid when required | **PASS** | `get_artifacts_dir("fixtures/m09_06_grpo")` at [1] → `artifacts/fixtures/m09_06_grpo/{arithmetic_train.json, policy_warm.pt}`; `DEVICE = get_device()` and both printed at [1]; no `.cuda()`, no absolute paths, no `sys.path`/`os.chdir`, no network imports (`requests/urllib/httpx/socket/huggingface_hub/tiktoken/datasets` = 0 hits); seeds fixed (123 at [1], 321 at [20], 555 at [60], 2024 at [64]). **Both branches now valid:** default path 9.2 s, `else:` branch 14.1 s with 0 tracebacks (§6) |
| 9 | Strict file ownership; promoted module/test match `INTERFACES.md`, pass ruff + pytest, and match the inline implementation | **PASS** | Module matches the contract exactly: `group_advantages(rewards)`, `clipped_policy_loss(ratios, advantages, clip_eps=0.2)`, `grpo_loss(logprobs, old_logprobs, advantages, mask, *, clip_eps=0.2, kl_coef=0.0, ref_logprobs=None) -> (loss, {"clip_fraction","approx_kl","entropy"})`; `group_advantages` raises `ValueError` below two rollouts ([28]'s claim verified verbatim); `grpo_loss` rejects a non-bool mask with exactly the message quoted at [47]. ruff `All checks passed!`; pytest **27 passed**. Wrap-up [70] asserts module ≡ inline and printed `advantages/clipped loss/grpo loss/diagnostics agree : True` ×4 + `library check: OK`. Only `owned_files` touched |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | Books `/11/2026-12-11` (b1, b2) and `/12/2026-12-12 13:13` (dl); `AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `pyproject.toml`, `uv.lock` all 2026-12-12 — all predate the 13:12:31 local author claim; no `artifacts/tmp/m09_06_grpo/`; fixtures stored under `get_artifacts_dir()` not scratch. No `src/`, `tests/` or governance file changed after the claim (only the notebook, QA-refreshed) |

**Result: 10/10 PASS → VERDICT: PASS.**

---

## 3. Cross-checked quoted numbers (20 checks)

Every value below was re-read from refreshed stdout or re-measured independently; the six `<details>`
solutions were additionally re-executed in a fresh namespace and matched byte-for-byte.

| # | Cell(s) | Quoted / claimed | Measured | Result |
| ---: | :--- | :--- | :--- | :--- |
| 1 | [1] | `torch: 2.15.0+cpu`, `device: cpu`, `FAST_DEMO: True \| group size: 8 \| steps: 12 \| max new tokens: 6` | identical | ✅ |
| 2 | [12] | `problems: 8 \| first: What is 2 + 3?`, `answer key: ['5','5','6','7','5','8','8','8']`, `vocab size: 18` | identical | ✅ |
| 3 | [13] | "`'5'` and `'8'` each appear three times"; "three out of eight by luck" | printed map `{'5': 3, '6': 1, '7': 1, '8': 3}`; `3` correct | ✅ |
| 4 | [13] | "the wrapper `\boxed{` is *one* vocabulary token, not seven characters" | `len(r"\boxed{") == 7`, `TOKENS.count(r"\boxed{") == 1` | ✅ |
| 5 | [14]/[15] | `parameters: 5682`; "`18 × 16 = 288`", GRU "`4800` in total", head "`32 × 18 + 18 = 594`" | `288 + 4800 + 594 = 5682` | ✅ |
| 6 | [14]/[15] | `logits: shape=(1, 5, 18), dtype=torch.float32, device=cpu` | identical | ✅ |
| 7 | [15] | "`logits[-1]` … returns the whole last sequence, a `(5, 18)` tensor" | measured `torch.Size([5, 18])`; `logits[0,-1]` → `torch.Size([18])` | ✅ |
| 8 | [16]/[17] | `warm-up steps: 30`, `cross-entropy … 0.2451`, `checkpoint: policy_warm.pt` | identical | ✅ |
| 9 | [18]/[19] | `aligned answer loss: 0.2693 \| shifted-by-one loss: 4.5748`; "roughly seventeen times worse" | `4.5748 / 0.2693 = 16.99` | ✅ |
| 10 | [20]/[21] | eight rollouts `\boxed{5},\boxed{7},\boxed{5},\boxed{8},\boxed{8},\boxed{5},\boxed{5},\boxed{5}`; `completion lengths: [4,4,4,4,4,4,4,4]`; `same length … True` | identical (twice) | ✅ |
| 11 | [27]/[28] | `toy advantages: tensor([ 0.8659, 0.8659, -0.8659, -0.8659])`; std `0.5774`; `0.5/(0.5774+0.0001)=0.8659` | exact (`std([1,1,0,0]) = 0.57735`) | ✅ |
| 12 | [27]/[28] | `std of a single reward: tensor(nan)`, `advantage … tensor([nan])` + non-positive-dof `UserWarning`; module raises `ValueError` | identical, warning present; module error: `group_advantages needs at least two rollouts to compare, got G=1; torch.std of a single value is nan` | ✅ |
| 13 | [29]/[30] | `reward_avg : 0.25 \| reward std: 0.4629`; `advantages … [-0.5399 … 1.6198]`; "about three to one" | `1.6198 / 0.5399 = 3.00` | ✅ |
| 14 | [36]/[37] | `clamped: tensor([0.8000, 0.9500, 1.0000, 1.0500, 1.2000])`, `values inside [0.8, 1.2]: 5 of 5`; gotcha "`0.6` and `0.79` both print as `0.8`" | identical; `clamp([0.6, 0.79]) -> tensor([0.8000, 0.8000])` | ✅ |
| 15 | [39]/[40] | `torch.min(a,b) = [0.9,1.2,0.7]`, `torch.min(a) = 0.7`, python-min message `Boolean value of Tensor with more than one value is ambiguous` | identical | ✅ |
| 16 | [42]/[43] | `old probabilities: [0.3679, 0.1353, 0.1353]`, `new: [0.4493, 0.2231, 0.0498]`, ratios `[1.2214, 1.6487, 0.3679]` | `exp(-1.0)=0.3679`, `exp(-0.8)=0.4493`, ratio `1.2214` | ✅ |
| 17 | [44]/[45] | `pessimistic pick: [1.2, 1.2, -0.8]`, `clipped policy loss: -0.5333`; "`-0.8` smaller than `-0.3679`" | `(1.2+1.2-0.8)/3 = 0.5333` | ✅ |
| 18 | [46]/[47] | ids assume `6=\boxed{`, `7=}`, `3=<eos>`, `13=5`, `15=7`, `16=8`; "five rows hold `13`"; `real tokens: 32 of 32` | vocab indices confirmed; `13` appears 5×, `15` 1×, `16` 2× | ✅ |
| 19 | [48]/[49] | `logprob shape: torch.Size([8, 4])`; "`-0.3784` for a 5 (≈0.685)", "`-2.0630` for an 8 (≈0.127)", "`-3.0008` for a 7 (≈0.050)" | `exp(-0.3784)=0.685`, `exp(-2.063)=0.127`, `exp(-3.0008)=0.0498` | ✅ |
| 20 | [50]/[51] | `loss: tensor(-2.2352e-08)`, `entropy: 0.2911163568496704`; "`exp(-0.2911)≈0.747`", "`exp(0.25)≈1.284`", entropy drop "exactly the `0.25`" | `0.2911163568 − 0.0411163345 = 0.2500000223`; printed `0.04111633449792862` | ✅ |
| 21 | [52]/[53] | width "comes from `completion_ids.shape[1] + 2`", `masked tokens: 32 of 48`, `loss with padding: tensor(-1.4901e-08)`, `same as before: True`, diagnostics `0.291116327047348` vs `0.2911163568496704` | identical | ✅ |
| 22 | [54]/[55] | `real tokens: [4, 4, 2]`, `masked loss: -0.1000`, `unmasked loss: -0.1667`; "four tokens at `-1.0`, four at `+1.0`, two at `-0.5`" | `(−1−(1))/10 = −0.1`; `(−1−(1)−2)/12 = −0.1667` | ✅ |
| 23 | [60]/[61] | samples incl. `\boxed{68}<eos>`; "the digits are `6, 7, 68, 5, 6, 5, 5, 5`"; "invented a fifth token"; `entropy: 0.5225915908813477` | digit list matches all eight samples; decoded token sequence of `\boxed{68}<eos>` = `['\boxed{','6','8','}','<eos>']` (5 tokens); entropy identical | ✅ |
| 24 | [64]/[65] | all 12 step rows, `greedy after: \boxed{8}<eos>`, `p(correct) after: 0.9996`, `reward_avg per step: [0.0, 0.125, 0.25, 0.75, …, 0.75]` | every row identical to stdout; "then the same two measurements again" order now matches | ✅ |
| 25 | [66]/[68] | `mean reward_avg: 0.6771`, `steps with zero gradient: 3 of 12`; "zero-gradient steps are 1, 10, 11" | re-executed solution prints exactly that; mean = `8.125/12 = 0.67708` | ✅ |
| 26 | [6]/[7] vs PDF p. 215 (fig. 6.9) | logprobs `[-7.9243, -20.1546, -16.6130, -23.3677]`, `pg_loss -2.5764`, advantages `±0.8659` | figure 6.9 prints exactly those values and the same advantage pair | ✅ |

All six `<details>` solutions re-executed byte-exact: [10] `[1.0, 1.0, 0.5, 0.0]`; [24] eight answers +
`[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]` + `correct rollouts: 2.0 of 8`; [33]
`tensor(-0.)`; [58] `tensor([1.2214, 1.6487, 0.3679])`; [68] `0.6771` / `3 of 12`; [71]
`advantages: tensor([0., …])` + `loss: tensor(-0.)`.

---

## 4. Gotcha ledger — 20/20 reproduce

All 20 `> **Watch out:**` callouts were checked against refreshed stdout or re-run on `torch 2.15.0+cpu`.
Cells: [4], [7], [13], [15], [17], [19], [21], [28], [30], [37], [40], [43], [45], [47], [49], [51],
[53], [55], [61], [65].

| Cell | Claim | Reproduction |
| ---: | :--- | :--- |
| [4] | prose `'The final answer is 83'` earns the same `0.0` as a wrong answer | [3] stdout: `extracted: None \| reward: 0.0`; `'38' \| reward: 0.0` ✅ |
| [7] | negative `pg_loss` is not a bug; do not read loss as progress | [6] `-2.5764`; [64] loss oscillates while reward rises ✅ |
| [13] | `\boxed{` is one vocabulary token, not seven characters; a real LLM splits it | `len(r"\boxed{") == 7`; `TOKENS.count(r"\boxed{") == 1` ✅ |
| [15] | the row you want is `logits[0, -1]`, not `logits[-1]` | measured `logits[-1]` → `(5,18)` silently; `logits[0,-1]` → `(18,)` ✅ |
| [17] | checkpoint written unconditionally vs JSON fixture only when missing | [12] `if not problems_path.exists()`; [16] unconditional `torch.save`; `policy_warm.pt` mtime advanced on every re-run while `arithmetic_train.json` (12:44) stayed untouched ✅ |
| [19] | aligned vs shifted-by-one both finite, both train; only the number tells | printed `0.2693` vs `4.5748` ✅ |
| [21] | `set_seed(321)` makes the group reproducible | fresh-namespace replay reproduced the eight strings exactly ✅ |
| [28] | `G >= 2`; `torch.std` of one value is `nan`; module raises `ValueError` | [27] prints `nan` + warning; module message quoted in §3 row 12 ✅ |
| [30] | an advantage is not a reward/probability | [29] stdout `-0.5399 … 1.6198`, mean/sum `0.0` ✅ |
| [37] | after clipping `0.6` and `0.79` both print `0.8`; count unclipped ratios for `clip_fraction` | measured `tensor([0.8000, 0.8000])`; [50] computes `outside` from unclipped ratios ✅ |
| [40] | single-arg `torch.min` silently drops the per-token comparison | [39] `torch.min(a) = 0.7`; two-arg form is elementwise ✅ |
| [43] | first-update ratio is exactly `1.0` (same forward pass) | [50] `clip_fraction 0.0`, `approx_kl 0.0`, loss `-2.2352e-08` ✅ |
| [45] | clipping bounds the update, not the loss sign; `A<0` makes the clip branch more negative | [44] `-0.8` vs `-0.3679` ✅ |
| [47] | int mask is silent for the inline loss; the promoted module raises `ValueError: mask must be a boolean tensor, got dtype torch.int64` | inline `grpo_loss(..., int_mask)` printed `-2.2352e-08` with identical diagnostics (all `True`); module raised exactly `mask must be a boolean tensor, got dtype torch.int64` ✅ |
| [49] | M9.5 `sequence_logprob` is `@torch.no_grad()`; `.backward()` raises | [48] `frozen backward: element 0 of tensors does not require grad and does not have a grad_fn` ✅ |
| [51] | near-zero first loss ≠ zero gradient; two distinct causes | [50] gradient norm `0.7192` non-zero with loss `~0`; [61] unanimous group `grad_norm 0.000` ✅ |
| [53] | mask must be in numerator *and* denominator; padded/unpadded agree | [52] `loss with padding -1.4901e-08`, `same as before: True`, diagnostics within `1e-6` ✅ |
| [55] | padded columns carry their own advantage term; mask reweights | [54] `-0.1000` masked vs `-0.1667` unmasked ✅ |
| [61] | a group needs mixed successes/failures; watch `reward_avg` | [60] eight samples, all `0.0` rewards, zero advantages ✅ |
| [65] | loss is not progress; `reward_avg`/`p(correct)` are | [64] loss jumps `0.0000 → -0.0366 → 0.0154 → 0.1455` while `reward_avg` climbs ✅ |

---

## 5. `FAST_DEMO = False` end-to-end — prior blocker resolved

Method: notebook loaded with `nbformat`, cell [1] flipped to `FAST_DEMO = False` **in memory only**
(no file write — QA did not edit the notebook), executed with
`nbclient.NotebookClient(kernel="llm-reasoning-lab", allow_errors=False)`.

Else config at [1]: `group_size 8, steps 50, max_new_tokens 512, temperature 0.8, lr 1e-5, warm_steps 0`.

Outcome: **14.1 s wall, executes end to end, 0 tracebacks, 50/50 step lines.** Cell [52]'s fix is in
place — `wide_width = completion_ids.shape[1] + 2` (book-scale width 55) — and every claim in cell [2]
reproduces:

| [2] claim | Independent measurement |
| :--- | :--- |
| "eight rollouts of up to 512 tokens, fifty optimizer steps at `lr=1e-5`, and no warm-up" | [1] `FAST_DEMO: False \| group size: 8 \| steps: 50 \| max new tokens: 512`; [16] `warm-up steps: 0` |
| "That configuration executes end to end" | 50/50 steps, no exception |
| "records no learning" | [64] `p(correct) before: 0.0607` → `p(correct) after: 0.0607` |
| "every rollout is random tokens" | [20] lengths `[12, 4, 3, 55, 17, 35, 55, 38]`, `same length for every rollout? False`; [29] all rewards `0.` |
| "all fifty steps print `reward_avg=0.000`" | 50 step lines, **0** with a non-zero `reward_avg` |
| "the greedy answer stays `3555<eos>` before and after training" | [64] `greedy before: 3555<eos>` and `greedy after: 3555<eos>` |
| [52] "the cell widens whatever group 9.22 produced instead of assuming four-token completions" ([53]) | [48] `logprob shape: torch.Size([8, 55])`; [52] executes, `masked tokens` and `same as before` printed |

Cross-path integrity: [70] `library check: OK` also holds on the `else:` path, and the default
`FAST_DEMO=True` numbers are unchanged (§3), so the width fix is genuinely data-derived.

---

## 6. Promoted module and test

* `grpo.py` implements exactly the `INTERFACES.md` surface (§2 row 9); docstrings and `ValueError`
  messages match the notebook's prose, including the `G >= 2` guard claimed at [28] and the non-bool
  mask rejection claimed at [47].
* Wrap-up [70] recomputes advantages from the same eight rewards, compares the modelled clipped loss on a
  shared ratio vector, and re-evaluates the masked GRPO loss plus all three diagnostics; the asserts run
  after the printed summary (`advantages agree : True`, `clipped loss agree : True`,
  `grpo loss agree : True`, `diagnostics agree : True`, `library check: OK`).
* `kl_coef`/`ref_logprobs` exist only in the promoted module (INTERFACES requires them); the inline
  version omits the KL penalty and both [69] and [71] disclose that omission — no mismatch. The PDF also
  confirms the KL term belongs to the next chapter ("In the next chapter we add a KL term here"), so the
  disclosure is factually accurate.

---

## 7. Anatomy, depth and repetition

* Lessons carry 3–10 producing code cells each, with Markdown → Code → walkthrough repetition
  (9.24 has 10 producing cells and 9 callouts). All five lessons exceed the 120-word concept floor.
* Key Takeaway / Try it yourself / starter / `<details>` present exactly once per lesson
  ([8]–[10], [22]–[24], [31]–[33], [56]–[58], [66]–[68]); the wrap-up adds a book-style exercise
  in [71] and a library-check pair [69]–[70]. `starter_code_cells: 5`, `details_blocks: 6`.
* No stub markers, no bare `except:`, no unseeded random draws, no `os.chdir`/`sys.path`, no duplicated
  prose blocks found.
* ASCII diagrams at [2], [5], [11] (two), [25], [34], [59], [63] — at least one per lesson that changes
  a shape/flow.

---

## 8. Offline / device / artifacts / ownership

* Offline: only `json`, `torch`, `torch.nn.functional`, `torch.nn`, `from_scratch_lib` (common,
  verifier, scoring, grpo). Zero network keywords; no API keys, no gated downloads.
* Every tensor/model moves through `DEVICE`; no `.cuda()`, no absolute paths.
* Fixtures: `artifacts/fixtures/m09_06_grpo/arithmetic_train.json` (1,787 B, written once at 12:44 and
  re-read) and `policy_warm.pt` (26,053 B, the model's `state_dict`, rewritten unconditionally on each
  run exactly as [17] states).
* Ownership: the author's retry changed only `09_reasoning_rl/m09_06_grpo.ipynb` prose/code; `grpo.py`
  (12:39) and `test_grpo.py` (12:39) predate the 13:12 claim and were re-verified here anyway. QA only
  refreshed notebook outputs. `books/`, `src/`, `tests/` and governance files all predate the claim;
  no `artifacts/tmp/m09_06_grpo/`.

---

## 9. Advisories (non-blocking)

1. **A1 — cell [12] length.** 40 non-blank lines (49 physical) vs the 25-line target and 40 ceiling; it
   sits exactly on the ceiling, not over. [13] digests the output map, the fixture and the tokenizer
   conceptually but does not walk each helper line by line. Splitting the vocabulary half into its own
   cell would bring it comfortably under the ceiling.
2. **A2 — cell [13] shortcut quote.** The fenced block reproduces every line verbatim but omits the
   printed `times each answer appears: {'5': 3, '6': 1, '7': 1, '8': 3}` line that the cell emits between
   `answer key` and `vocab size`. The prose that follows quotes that measurement correctly
   ("three times" each), so nothing contradicts stdout; including the line would make the block exact.
3. **A3 — cells [49] and [51] shortcut quotes.** [49] omits the `frozen scorer`/`frozen backward` lines
   (the gotcha quotes the exception text verbatim) and [51] omits
   `gradient norm at the first update: tensor(0.7192)` while relying on the non-zero gradient. Neither
   contradicts stdout; completing both blocks would tighten fidelity.
4. **A4 — `else:` branch is a book-hyperparameter stand-in, disclosed.** The `else:` branch keeps the
   book's scales (`group_size 8`, `max_new_tokens 512`, `steps 50`, `lr 1e-5`, `warm_steps 0`) but runs
   the tiny GRU rather than Qwen3-0.6B, and [1]/[2] say so and state that the run records no reward. This
   is consistent with the CPU-only host and the task's `requires_fast_demo` contract; an explicit pointer
   to where the real Qwen3-0.6B path lives would help a reader looking for the full model.
5. **A5 — clipping is next-chapter material in the source book.** The PDF slice states that "clipped
   policy ratios… we'll cover… in the next chapter"; the task manifest nevertheless requires
   `clipped policy ratio` / `torch.clamp` / `torch.min` as owned gap APIs for 9.24, so this is per spec.
   The notebook does not misattribute clipping to this chapter, and [43]/[71] correctly defer the KL
   penalty to the next chapter; a one-clause provenance note would remove any doubt.

---

## 10. Transition

```text
uv run python scripts/task_ctl.py transition m09_06_grpo --to ready_to_integrate --agent qa-wf28-m09_06_grpo \
  --review-report tasks/reviews/m09_06_grpo.md \
  --verified-cmd "qa execute+validate+rubric" --duration 9.2
```

`attempts` is 2 and `max_attempts` is 2, but the PASS path targets `ready_to_integrate`, so no
auto-block applies.

---

## VERDICT: PASS

The retry clears both blockers from the previous review. Cell [52] now derives the padding width from the
data (`wide_width = completion_ids.shape[1] + 2`), so the `FAST_DEMO = False` branch executes end to end
in 14.1 s with **0 tracebacks** and 50/50 steps, and cell [2]'s promise — "executes end to end… all fifty
steps print `reward_avg=0.000`, and the greedy answer stays `3555<eos>` before and after training" — was
reproduced in full by an independent in-memory run. The default path is excellent: 9.2 s clean CPU run,
10,556 Markdown words across five full lessons, five JIT micro-lessons before production use, 20/20
gotchas reproducing, 184 quoted lines reconciled with zero stdout mismatches, all six starter solutions
byte-exact, an originality scan with zero 10-/12-gram overlap against `b2` pp. 204–249, a promoted module
that matches `INTERFACES.md` with ruff clean and 27 passing tests, and clean ownership/offline/scratch
hygiene. Advisories A1–A5 are wording/length polish and do not gate integration.

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m09_06_grpo` | **PASS** | Markdown cells [0, 63] only (2 of 72) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | None blocking. The cell-63 M0.4/M0 references are both replaced with new-home links. |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 09_reasoning_rl/m09_06_grpo.ipynb --require-executed` → PASS.
- Rewrites: 2 `part0` links rewritten: `04_autograd.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb` for `.detach()` (cells 0, 63, label `.detach()` / `1.0 Tensors, computation graphs, and gradients`); the bare "from M0" training-loop sentence at cell 63 now links to `1.3 Loss, gradients, and the first learning step`; total 3 owner links.
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `.detach` (owner `m01_01_neuron_classification`) reminder + link at cells 0 and 63; `F.log_softmax` (owner `m09_05_logprob_refinement`) and `sympy` (owner `m09_03_math_verifier`) links preserved.
- Preservation: All 10 pre-existing non-M0 local links preserved (including `m09_03`, `m09_04`, `m09_05`, `m09_08`, `m06_06`).
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
