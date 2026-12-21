# QA Review — M9.5 Log Probabilities and Self-Refinement (attempt 2)

- **Task:** `m09_05_logprob_refinement` (attempt 2 retry; `attempts=2`, `max_attempts=2`)
- **Notebook:** `09_reasoning_rl/m09_05_logprob_refinement.ipynb`
- **Promoted module / test:** `src/from_scratch_lib/book2/scoring.py` / `tests/book2/test_scoring.py`
- **QA agent:** `qa-m09-05` (fresh; `author_history[-1] = author-wf24-m09_05_logprob_refinement`)
- **Prior review:** attempt 1 FAIL (8/10) on the `FAST_DEMO = False` branch — blockers B1 (96 rows collapsed
  to 8 conversations), B2 (cell [41] full-mode claim false), B3 (cell [55] table paired a draft with a
  different text's score).
- **Verdict:** **PASS (10/10)** — all three prior blockers are fixed and reproduce on a fresh
  `FAST_DEMO = False` run; the default `FAST_DEMO = True` path is byte-stable, and every quoted number,
  starter solution, book exercise and `> **Watch out:**` claim was independently re-executed.
- **Transition:** `in_review → ready_to_integrate`.

| Field | Value |
| :--- | :--- |
| `execute --device cpu --timeout 60` (default path) | **6.8 s** tool (reported) / **8.06 s** PowerShell wall clock |
| `FAST_DEMO = False` scratch copy (only the flag flipped) | **7.5 s** tool / **8.76 s** wall, **0 tracebacks**, 96 unique conversations |
| `validate --require-executed` | **PASS** (`kernel=llm-reasoning-lab, code=28, cells=74`) |
| `ruff check scoring.py test_scoring.py` | **All checks passed!** |
| `pytest tests/book2/test_scoring.py` | **20 passed in 2.00 s** |
| Re-execution probe suite (numbers + gotchas + solutions + exercises) | **127 / 127 checks PASS** |
| Artifacts / scratch | `artifacts/tmp/m09_05_logprob_refinement/` **absent**; QA scratch deleted; QA-created `refinement_transcripts_full.json` deleted (tiny fixture retained) |

`stats --json` snapshot (default path, after QA re-execution):

```json
{
  "total_cells": 74,
  "markdown_cells": 46,
  "code_cells": 28,
  "markdown_words": 11238,
  "avg_words_nontrivial_markdown": 244.3,
  "details_blocks": 6,
  "starter_code_cells": 5,
  "executed_code_cells": 28,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "09_reasoning_rl\\m09_05_logprob_refinement.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

`execution_count` is contiguous `1..28`; `nbformat 4.5`; no unbalanced `$`/`$$`/`<details>` in any
Markdown cell.

---

## 1. Ten-point rubric

| # | Rubric point | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → `PASS … (kernel=llm-reasoning-lab, code=28, cells=74)`; 74 cells (46 md / 28 code); `execution_count` contiguous 1–28; html/latex delimiter audit 0 imbalance. |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s when `requires_fast_demo` | **PASS** | `execute --device cpu --timeout 60` → **6.8 s** tool / **8.06 s** wall; 28/28 code cells executed; `tracebacks: 0`. Setup [1] prints `torch: 2.15.0+cpu`, `device: cpu`, `FAST_DEMO: True \| samples per problem: 1 \| refinement rounds: 2`. |
| 3 | All `required_lessons` present verbatim, full incremental depth, no rushed tail, no stubs, no >40-line undigested wall | **PASS** | Exact `##` headings in order: **[3]** `## 9.16 Token probabilities and log probabilities`, **[22]** `## 9.17 Scoring sequences and confidence`, **[35]** `## 9.18 Self-refinement loops`, **[54]** `## 9.19 When refinement helps`, **[62]** `## 9.20 Evaluating inference-time scaling`. Per-lesson Markdown words **2653 / 1845 / 2579 / 1395 / 1193** (notebook total 11 238, floor 2 000) and producing code cells **6 / 4 / 7 / 2 / 2** (floor 2). `stub_markers: []`; 5 starter cells, one per lesson. Cell [63] is 43 substantive lines (over the 40-line soft ceiling) but is line-by-line digested by [64] — **advisory A2**; every other non-starter cell is ≤44 physical / ≤38 substantive lines. |
| 4 | Every `owned_gap_apis` API micro-taught before production use; every `referenced_gap_apis` reminder + working link | **PASS** | **`F.log_softmax`** md [6] → toy cell [7] (six logits + extreme pair) → walkthrough [8], before first production use [17]; **`torch.gather`** md [9] → toy `(2,4)`→`(2,1)` cell [10] (fancy-indexing equality, short-index broadcast, out-of-range probe) → walkthrough [11], before [17]; **sequence log-probability** md [25] → 3-token identity cell [26] → walkthrough [27], before scorer [28]; **self-refinement** md [46] → gate toy [47] → walkthrough [48], before loop [49]. Referenced: `torch.log` reminder + link in [0] and again in [6] (`../07_llm_pipeline/m07_03_pretraining.ipynb`); `sympy` reminder + link in [0] (`m09_03_math_verifier.ipynb`); both targets exist on disk. |
| 5 | Every non-starter cell has an accurate walkthrough; executed-behaviour claims match stdout, gotchas reproduce | **PASS** | All 23 non-starter code cells are immediately followed by a Markdown walkthrough that quotes their own stdout (`quotes output=True` for every pair). **127/127 independent re-execution probes PASS**, covering 24 quoted-number blocks, all 20 `> **Watch out:**` gotchas, all 5 starter solutions and both book exercises (§3/§4). The three attempt-1 rubric-5 blockers are fixed and reproduce on a fresh `FAST_DEMO = False` run (§2). |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | 9.16 → [19] Key Takeaway/Try it, starter [20], `<details>` [21]; 9.17 → [32],[33],[34]; 9.18 → [51],[52],[53]; 9.19 → [59],[60],[61]; 9.20 → [67],[68],[69]. `details_blocks: 6` = 5 lesson solutions + the wrap-up's book exercises [73]; `starter_code_cells: 5`. |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced LaTeX, faithful book facts | **PASS** | Prose ↔ `b2` PDF pp. 161–203: **0 shared 12-grams, 0 shared 20-grams**, longest shared word run **9** words (“viewed as a function of the model’s weights”, a standard definition phrase). The attempt-1 verbatim refine instruction is now freshly worded (“Rework the answer in light of the critique.”), and the critique prompt is fresh against listing 5.10. 4 ASCII/flow diagrams ([3], [12], [35], [62]) on shape/flow changes; 0 unbalanced `$`/`$$`. Book facts checked: Table 5.1 (baseline 15.2 %, no-scorer 25.0 %, heuristic 21.6 %, avg-logprob 21.4 %, all 500 MATH-500 samples, `cuda` DGX Spark) supports the [64] aside; `0.0 >= 0.0` always-accept note matches [49]; Qwen3-0.6B base model matches book p.54. |
| 8 | Artifact I/O via `get_artifacts_dir()`, device via `get_device()`, `FAST_DEMO = True` **and a valid/faithful `else:`** | **PASS** | `set_seed(123)`, `DEVICE = get_device()`, torch/device printed in [1]; artifact I/O through `FIXTURE_DIR = get_artifacts_dir("fixtures/m09_05_logprob_refinement")` ([1], write+read-back [40]); no absolute paths, `sys.path`, `os.chdir`, `.cuda()`, network imports or API keys (0 hits). **Fixed full branch** — scratch copy with only `FAST_DEMO = True → False` executed end-to-end: 0 tracebacks, `transcripts: 96`, `assistant questions: 96`, no `KeyError`, coherent 96-row table; [2]/[41] now describe the branch as a “larger and *different* experiment” whose numbers are “not comparable” — which reproduces (§2). |
| 9 | Strict file ownership; promoted module/test match `INTERFACES.md`, pass ruff + pytest, match the inline implementation | **PASS** | Signatures match `INTERFACES.md` §`book2/scoring.py` exactly: `token_logprobs(model, input_ids, *, device="cpu") -> (B,T-1)`, `sequence_logprob(model, prompt_ids, completion_ids, *, device="cpu")`, `sequence_entropy(logits) -> (B,)`, `score_completion(model, prompt_ids, completion_ids, device="cpu") -> {"logprob","length","perplexity"}`, with `ValueError` validation. `ruff`: **All checks passed!**; `pytest`: **20 passed in 2.00 s**. Wrap-up [71] imports the module and asserts token-logprob `allclose`, total/length vs inline mean, `length == completion.numel()`, and per-position entropy `allclose`; executed stdout `token logprobs agree: True … library check: OK`. Ownership: only the three `owned_files` carry author-window mtimes (`scoring.py` 06:13:00, `test_scoring.py` 06:13:07 — unchanged from attempt 1; notebook last author-written before its 06:47:10 review transition, then QA-refreshed 06:53:15); `book2/__init__.py` 05:59:31 predates the claim, so it was not touched. |
| 10 | `./books/` and governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | Both `books/` PDFs mtime 2026-12-11 19:12 (predate every author window); governance predates the author windows too: `AGENTS.md` 12-12 13:22, `STYLE_GUIDE.md` 12-12 23:43, `INTERFACES.md` 12-12 22:17, `CURRICULUM.md` 12-12 13:21, `pyproject.toml`/`uv.lock` 12-12 13:22, `common.py`/`test_common.py` 12-11 19:25, `scripts/*` ≤12-12 13:34. `artifacts/tmp/m09_05_logprob_refinement/` **absent**; QA scratch and the QA-created full-mode fixture were deleted. No git operations were run. |

**Result: 10/10 PASS → VERDICT: PASS.**

---

## 2. Prior blockers re-verified (all fixed)

A scratch copy of the notebook with **only** `FAST_DEMO = True → False` changed was executed from the
repo root (`--device cpu --timeout 60`): **7.5 s tool / 8.76 s wall, 0 tracebacks**.

**B1 — recorded-assistant collapse — FIXED.** Rows now carry a unique key and the assistant is keyed by it
([40] emits `"id": f"{country}#{sample}"`; [42] `self.rows = {row["id"]: row for row in rows}`,
`respond(self, row, kind, iteration=0)`, plus
`assert len(assistant.rows) == len(transcripts)`). Executed full-mode evidence:

```text
cell 40: transcripts: 96 | file: refinement_transcripts_full.json
         behaviours: {'fix': 24, 'break': 24, 'steady': 24, 'trap': 12, 'regress': 12}
cell 42: assistant questions: 96      (assert one-entry-per-row passed; no KeyError anywhere)
cell 55: 96-row table, draft column paired with its own score (per-row assert passed)
cell 57: egypt [round 1/3] … [round 3/3]; italy [round 1/3] …
cell 63: 0|baseline 48/96 50.0% … 3-round rows show rounds=3
```

The full-mode table is coherent — every printed `score before` belongs to the `draft` printed beside it
(e.g. `germany | break | berlin | bridge | -4.4589 | -4.1073 | True | True -> False`), because cell [55]
now asserts `abs(step["score_before"] - logprob_scorer(row["draft"], row["prompt"])) < 1e-6` for every row.

**B2 — cell [41] full-mode claim — FIXED.** The sentence now reads “the full mode is a larger and
*different* experiment: its numbers are not comparable to the eight-row table above, and 9.20 shows that
rounds alone change the outcome”, and it states the 96 distinct ids (`germany#0 … egypt#11`) and the
2 → 3 round-budget change. Cell [2] was updated the same way (“8 rows, 8 recorded conversations … to
twelve samples per problem (96 rows, 96 recorded conversations, each addressed by its own `id` …) and from
two refinement rounds to three”). Executed full mode confirms both: 96 rows / 96 `assistant.rows`, and
`[round 1/3]` in [57] / `rounds=3` in [63].

**B3 — cell [55] table pairing — FIXED.** The per-row guard above is now in the cell; full-mode stdout is
internally consistent, and the printed `draft` is the text whose score is reported.

The default `FAST_DEMO = True` path was re-executed after the full-mode audit, and every quoted value in §3
and §4 is identical to the re-executed stdout (no drift).

---

## 3. Quoted-number cross-check (default path) — re-executed, 127/127 PASS

Every value below was read from fresh executed stdout and independently recomputed in-process.

| # | Quoted in | Claim | Re-executed / recomputed | Verdict |
| ---: | :--- | :--- | :--- | :--- |
| 1 | [5] | `sum : 0.9999999403953552`; `0.6337/0.2331 ≈ 2.72` | identical; ratio 2.7186 | MATCH |
| 2 | [7], [8] | `largest gap : 0.0`; `softmax(-1000, 0) → [0., 1.]`; `F.log_softmax → [-1000., 0.]`; `-inf` contagious; `0 × -inf = nan` | identical | MATCH |
| 3 | [10], [11] | gather `(2,1)` = `[[0.4000],[0.4000]]`; short index → `0.3000`; `index 4 is out of bounds for dimension 1 with size 4` | identical; fancy-indexing equality True | MATCH |
| 4 | [13], [14] | `vocab size: 37`; `encode : [33, 12, 27, 16, 19, 6]` | identical; 38 raw − duplicate `milan` = 37 | MATCH |
| 5 | [15], [16] | `taught completions: 16`, `prefix rows: 68`, shapes `(1,4)`/`(1,4,37)`; `0.988 / 0.1248 / 0.4971` regimes | identical; `e^8/(e^8+36)`, `e^8/(8e^8+29)`, `e^8/(2e^8+35)` reproduce exactly | MATCH |
| 6 | [17], [18] | after `is`: `-0.0120 / -8.0120`; probas `0.98807 / 0.00033`; joint `-2.82767391204834`; misaligned ≈ `-8` lower | identical; ratio `e^8 = 2980.96` | MATCH |
| 7 | [23], [24] | joint probs `0.05915028229355812` vs `1.98427151190117e-05`; sum-of-probas `4.574200630187988`; sixty: prod `0.0`, log-sum `-138.1551055908203`, mean `-2.3025851249694824` | identical; `log(0.1)` matches to 1e-7 | MATCH |
| 8 | [26], [27] | sum `-4.5`, mean `-1.5`, `log(product of probas) -4.5`; `exp(total) 0.0111` vs `exp(mean) 0.2231` | identical | MATCH |
| 9 | [28], [29] | berlin `-0.24100299179553986`, bridge `-4.107307434082031`; off-by-one `-0.7009164690971375`; windows `[-0.6990,-0.0120,-0.0120]` / `[-2.0807,…]` | identical; `start = P-1 = 4` re-derived | MATCH |
| 10 | [30], [31] | entropy `0.1075 / 2.0904 / 0.7457 / 3.6109`; means `0.4819 / 0.9824`; flat `3.610917568206787` vs `log(37)=3.6109179126442243`; `nan` | identical; France→Lyon confident-but-wrong mean entropy is also `0.4819` | MATCH |
| 11 | [40], [41] | `transcripts: 8`; behaviours `fix 2, break 2, steady 2, trap 1, regress 1`; first row dict | identical; 8 unique ids | MATCH |
| 12 | [42], [43] | `assistant questions: 8`; heuristic `2.1978 / 1.7637`; `is berlin` = 9 chars, checked variant = 27 chars | identical; `1+1.5·e^(−9/40)`, `1+1.5·e^(−27/40)` | MATCH |
| 13 | [44], [45] | `-4.4589 → -0.1265`; heuristic `1.9098` vs `1.7637` | identical; recomputed from 6-token means | MATCH |
| 14 | [47], [48] | gate `+0.85 accepted`, `+0.60 rejected`, `kept: revised` | identical; `0.0 >= 0.0` accepts | MATCH |
| 15 | [49], [50] | round 1 accepted `-4.4589→-0.1265`; round 2 rejected `-0.2410`; final `'after checking it is berlin'`; rounds 2 | identical on fresh call | MATCH |
| 16 | [55], [56] | 8-row table; `4/8 → 5/8`; egypt gain `2.40`, france gain `4.22` | identical; `2.3992`, `4.2179`; per-row pairing assert | MATCH |
| 17 | [57], [58] | repaired `['germany','canada','egypt']`, broken `['france','brazil']`, accepted-wrong `['france','brazil']`, rejected-right `['italy']`; egypt/italy traces; `-4.1073` vs `-4.4589` = `0.35` format gain; `1.82` improvement | identical; `0.3516`, `1.8187` | MATCH |
| 18 | [63], [64] | tokens `39 / 177 / 297 / 177 / 297 / 177`; calls `8 / 24 / 40 / 24 / 40 / 24`; accuracies `50.0 / 75.0 / 62.5 / 62.5 / 50.0 / 25.0 %`; one problem = `12.5` pts | identical | MATCH |
| 19 | [65], [66] | deltas `+25.0 / +12.5 / +12.5 / +0.0 / −25.0`, factors `4.54× / 7.62×`; `120` extra tokens, `16` extra calls, `3.08×` extra | identical; `177/39 = 4.538`, `297/39 = 7.615`, `7.62−4.54 = 3.08` | MATCH |
| 20 | [71], [72] | `sequence logprob -0.7230`; `{'logprob': -0.7230089902877808, 'length': 3, 'perplexity': 1.2725248487573813}`; `entropy first three: tensor([0.1075, 0.1075, 0.1075])`; `library check: OK` | identical; `−0.24100299×3 = −0.72300897`; float==0-dim tensor → `tensor(True)` | MATCH |
| 21 | [73] | exercises: `2.259185531153811`, `1.7637346309113238`, winner `lyon`; `-4.4589 / -0.241 / -4.1073`, best `'is berlin'` | identical | MATCH |

Starter-solution replay in the notebook's own namespace after executing all 28 cells:
[21] `lyon : -0.012` / `paris: -8.012` ✔; [34] `mean logprob: -0.241` / `perplexity : 1.2725` ✔;
[53] `final: 'is ottawa'` / `accepted rounds: [True, True]` ✔; [61] `no-scorer correct: 6 of 8` ✔;
[69] `repeated accuracy: 0.625` / `matches table : True` ✔.

---

## 4. Gotcha reproduction audit — every `> **Watch out:**` re-run (20/20)

| Cell | Claim | Independently executed result | Verdict |
| ---: | :--- | :--- | :--- |
| 5 | don’t test `probas.sum() == 1.0`; `softmax(-1000,0)` max is exactly `1.0` | `0.9999999403953552` (6e-8 short); `[0., 1.]`; a 150 k-row sum misses by `1.2e-7`–`2.4e-7` (more) | ✅ |
| 8 | `-inf` is contagious; `0 × -inf = nan`; the entropy cell prints `nan` | `-inf + (-1) = -inf`; `-inf × 0 = nan`; [30] prints `nan` | ✅ |
| 11 | `gather` checks only the gathered dim; short index silently reads row 0 | `(1,1)` index on `(2,4)` → `tensor([[0.3000]])`, no error; col 4 refused verbatim | ✅ |
| 14 | `STOI.get(...)` hides typos: `'germny'` → `<unk>`, no raise | `encode(...) = [33,12,27,1]`, `decode = 'the capital of <unk>'` | ✅ |
| 16 | `torch.full((B,T,V))` per forward is fine at V=37, multi-GB at V=151 936, T=4096 | code is exactly that allocation + Python row loop; `1×4096×151936 float32 = 2.49 GB/call` | ✅ |
| 18 | off-by-one shift scores every token ≈`-8` lower | `misaligned` values `-8.0120 / -10.0807 / -8.6990` vs aligned `-0.0120 / -2.0807 / -0.6990` (=8.0) | ✅ |
| 24 | mixing probability+sum / logprob+product is silently meaningless | `4.5742` (sum of probas) printed, > 1 | ✅ |
| 27 | `exp(total)` vs `exp(mean)` differ: `0.0111` vs `0.2231` | `0.0111090 / 0.2231302` | ✅ |
| 29 | the `-1` in `start = P-1`; `P` skips the first answer token, `P-2` drags in a prompt token | `-0.2410` vs `-0.7009` window printed with the scored tokens | ✅ |
| 31 | `0*log(0) : nan`; entropy is not correctness | `nan`; France→Lyon (wrong, confident) has low mean entropy | ✅ |
| 41 | `respond` raises `KeyError` for an id it never recorded | `KeyError: 'germny#0'`; unknown kind → `ValueError: unknown response kind 'nonsense'` | ✅ |
| 43 | `make_logprob_scorer(model)(…)` in a loop rebuilds the closure per iteration | `make_logprob_scorer(model) is not make_logprob_scorer(model)` → True (new closure per call) | ✅ |
| 45 | gate units are not comparable across scorers | `-4.4589`-scale vs `1.9098`-scale printed side by side; gap `0.1461` ≈ `0.15` | ✅ |
| 48 | equality is the `score_fn=None` decision | toy gate `True/False`; `0.0 >= 0.0` accepts | ✅ |
| 50 | loop never breaks on stalls (spends round 2 for nothing); critique never reaches the revision | round 2 executed and rejected, `rounds: 2`; `revision_texts` ignores the critique | ✅ |
| 56 | `egypt` gain 2.40 vs `france` 4.22 — the larger gain is the wrong answer | `2.3992 / 4.2179`; france flips True→False | ✅ |
| 58 | italy’s second revision gains `0.35` from brevity alone | `-4.4589 → -4.1073`, both wrong-vs-truth scores; format-only gain `0.3516` | ✅ |
| 64 | 8 problems ⇒ 12.5 pts per answer; “the book reports the same shape” | `1/8 = 12.5 %`; b2 Table 5.1 confirms no-scorer best and avg-logprob worse | ✅ |
| 66 | `evaluate` recomputes the same recorded generation per configuration | three 1-round rows share identical text and `177` tokens each | ✅ |
| 72 | mixing a float with a 0-dim tensor yields a tensor-backed bool `tensor(True)` | verified `tensor(True)`; types differ (float vs 0-dim tensor) | ✅ |

---

## 5. `FAST_DEMO = False` end-to-end (prior blocking section — now clean)

Scratch copy with only `FAST_DEMO = True → False`, executed from the repo root:
**7.5 s tool / 8.76 s wall, 0 tracebacks, no `KeyError`**. Behavior matches what cells [2] and [41] state:

```text
cell 40: transcripts: 96 | file: refinement_transcripts_full.json
         behaviours: {'fix': 24, 'break': 24, 'steady': 24, 'trap': 12, 'regress': 12}
cell 42: assistant questions: 96                  (one-entry-per-row assert passed)
cell 55: 96-row table, coherent draft / score pairing (per-row assert passed)
cell 57: egypt round 1/3, 2/3, 3/3; italy round 1/3, 2/3, 3/3
cell 63: baseline 48/96 … rounds=3 rows present (round budget 2 → 3 as stated)
cell 71: library check: OK
```

There are no claims that the full-mode numbers equal the fast-mode table; on the contrary, the notebook
discloses that they are a different, larger experiment. The QA-created `refinement_transcripts_full.json`
was deleted after the audit.

---

## 6. Lessons, gap APIs, anatomy

- **Lessons 5/5**, exact headings at [3]/[22]/[35]/[54]/[62]; producing code cells 6/4/7/2/2 (floor 2);
  per-lesson prose 2653/1845/2579/1395/1193 words; notebook total **11 238** Markdown words.
- **Anatomy:** header [0] has title, `Module: M9`, `Source: Reasoning book (b2)`, `Printed pages: 136–178 ·
  PDF pages: 161–203`, hook, 3 prerequisites, 5-item learn list, new-API table, previously-learned table;
  setup [1] has imports, `set_seed(123)`, `get_device()`, torch/device print, `FAST_DEMO = True` + `else:`
  full config; per-lesson md→code→md cycles with verbatim output + a watch-out; each lesson ends
  Key Takeaway → Try it yourself → empty starter → `<details>`; wrap-up [70]/[71] proves the promoted
  module, [72]/[73] close with exercises and the next-notebook link.
- **Gap APIs:** 4/4 owned taught just in time on toy tensors; 2/2 referenced carry a reminder + link.
- **Links:** 9 occurrences / 5 unique targets; 4 resolve (`../06_transformers/m06_06_qwen3_model.ipynb`,
  `m09_03_math_verifier.ipynb`, `../07_llm_pipeline/m07_03_pretraining.ipynb`,
  `../01_learning/m01_02_mlp_multiclass.ipynb`). `m09_06_grpo.ipynb` ([73]) is the house planned-forward
  link: `tasks/items/m09_06_grpo.json` exists with `notebook_path: 09_reasoning_rl/m09_06_grpo.ipynb`,
  status `queued` — advisory **A1**.
- **Offline:** no network imports, no API keys, no download calls; fixtures are deterministic JSON under
  `get_artifacts_dir()`. Device: `get_device()` only, no `.cuda()`.

---

## 7. Ownership / scratch audit

| Item | Evidence |
| :--- | :--- |
| Author writes | Only the three `owned_files`: `scoring.py` 06:13:00 and `test_scoring.py` 06:13:07 (unchanged in attempt 2, unchanged from attempt 1), notebook last author-written before its 06:47:10 `review` transition; QA refreshed outputs at 06:53:15. |
| Untouched | `book2/__init__.py` 05:59:31 (predates claim 06:39:09 / attempt-1 claim 06:05:55); `book1/__init__.py` 06:07:50 and `PROGRESS.md` 06:47:18 are Integrator render writes, not this task's notebook/module; `books/` 12-11 19:12; all governance and `scripts/` predate the author windows. |
| QA writes | Refreshed notebook outputs (`nb_tool execute`), this report, temporary scratch — all removed. No notebook prose/code, `src/`, `tests/`, or governance edits. |
| Scratch | `artifacts/tmp/m09_05_logprob_refinement/` absent; QA scratch dir/files deleted; `artifacts/fixtures/m09_05_logprob_refinement/refinement_transcripts_tiny.json` remains as the notebook's own fixture (full-mode file deleted). |

---

## 8. Advisories (non-blocking)

1. **A1 — forward link.** [73] links `m09_06_grpo.ipynb`, not authored yet (manifest `queued`); path matches
   its manifest. House convention; Integrator must re-check when M9.6 lands.
2. **A2 — code-cell length.** [63] is 43 substantive lines (over the 40-line soft ceiling); [42] is 51
   physical / 38 substantive, [28] 44 physical / 34 substantive, [15] 44 substantive counting its class
   docstring. Each is line-by-line digested by its walkthrough, so rubric 3 passes; splitting
   `count_tokens/evaluate` from `baseline/runs/print table` in [63] would remove the last over-ceiling cell.
3. **A3 — originality nit.** Longest shared book run is 9 words (“viewed as a function of the model’s
   weights”), a standard statistical phrase; 0 shared 12/20-grams, so prose is original.
4. **A4 — coverage note.** 9.17 adds entropy/perplexity, which the book slice does not derive; the math is
   correct and executed (`log(37)` identity), so this is enrichment rather than a diversion.

---

## 9. Verdict

**VERDICT: PASS — 10/10 rubric points.**

- All three attempt-1 blockers are fixed and reproduce: the full-mode branch now holds 96 distinct
  conversations with a coherent per-row-scored table, and cells [2]/[41] describe it accurately.
- Default-path execution: **6.8 s** CPU, 0 tracebacks; `validate --require-executed` PASS (28 code / 74
  cells); 127/127 independent probes (24 quoted-output blocks, 20/20 gotchas, 5/5 starter solutions, 2/2
  exercises); 11 238 original Markdown words; promoted module matches `INTERFACES.md` with ruff clean and
  20/20 pytest; clean ownership and scratch.
- Advisories A1–A4 are non-blocking.
