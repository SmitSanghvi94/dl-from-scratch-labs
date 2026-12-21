# QA Review — `m09_08_distillation` (M9.8 Reasoning Distillation)

- **QA agent:** `qa-m09-08-final` (fresh: `author_history[-1] = author-wf26-m09_08_distillation`)
- **Claim:** 2026-12-14T06:43:15Z → status `in_review`; **attempts 2/2 — decisive review**
- **Notebook:** `09_reasoning_rl/m09_08_distillation.ipynb`
- **Promoted module / test:** `src/from_scratch_lib/book2/distill.py` · `tests/book2/test_distill.py`
- **Task:** 4 required lessons (9.30–9.33), `requires_fast_demo: true`, `owned_gap_apis` = `F.kl_div`,
  soft-target distillation; `referenced_gap_apis` = `F.log_softmax`, `torch.optim.AdamW`
- **QA wrote only:** this report and refreshed notebook outputs via `nb_tool execute`; a throwaway
  `FAST_DEMO=False` copy plus probe scripts under `artifacts/tmp/qa_m09_08_final/` (deleted). No
  notebook/src/test/governance edits, no git.

## Mechanical checks

| Check | Result |
| :--- | :--- |
| `nb_tool execute --device cpu --timeout 60` (clean host) | **14.8 s** (16.06 s wall incl. process start), exit 0 |
| `nb_tool execute` (during concurrent multi-agent CPU load) | 57.3 s, **identical output digest** `2fc82e6d…` → deterministic |
| `nb_tool validate --require-executed` | **PASS** (kernel `llm-reasoning-lab`, code=28, cells=68) |
| `nb_tool stats --json` | see snapshot below; tracebacks 0, stub markers `[]` |
| `ruff check src/from_scratch_lib/book2/distill.py tests/book2/test_distill.py` | **All checks passed** |
| `pytest tests/book2/test_distill.py -q` | **23 passed** (23 test functions, exit 0) |
| `FAST_DEMO=False` end-to-end (throwaway copy, timeout/cell 300 s) | exit 0 in **14.7 s**; 68/68 cells executed; stand-in generation degenerates (A1) |
| Module-vs-inline wrap-up (cells 64/66) | loss `2.356429`=`2.356429`, completion tokens `24`, step `1.571790`=`1.571790`, grad `2.727117`=`2.727117`, `parameters agree: True`, `library check: OK` |
| Relative links (9) | **9/9 resolve on disk** |
| `artifacts/tmp/m09_08_distillation/` | absent (clean) |

### `stats --json` snapshot

```json
{
  "total_cells": 68,
  "markdown_cells": 40,
  "code_cells": 28,
  "markdown_words": 10162,
  "avg_words_nontrivial_markdown": 254.1,
  "details_blocks": 4,
  "starter_code_cells": 4,
  "executed_code_cells": 28,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "09_reasoning_rl\\m09_08_distillation.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

nbformat 4.5 · kernel `llm-reasoning-lab` · 28 code cells, 4 starter (18/33/47/61), 24 non-starter,
every non-starter code cell followed by a Markdown walkthrough (verified cell-by-cell).

## 10-point rubric

| # | Check | Verdict | Evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid nbformat v4, kernel, no JSON corruption | **PASS** | `validate` PASS; nbformat 4.5; kernel `llm-reasoning-lab` |
| 2 | Clean CPU run, zero tracebacks, < 60 s | **PASS** | 14.8 s clean (16.06 s wall); 57.3 s only under heavy concurrent load, same digest; 0 tracebacks; deterministic |
| 3 | All `required_lessons`, full depth, no stubs/walls | **PASS** | headings cells 6, 20, 35, 49 (titles match manifest verbatim, "behavior"); words per lesson 2336/2271/2491/2090 = 10162; 6 code cells each (5 content + 1 starter); max code cell 34 non-blank lines (cell 4 `DISTILL_RECORDS` data, walkthrough cell 5); 0 stub markers |
| 4 | `owned_gap_apis` JIT micro-lessons; `referenced_gap_apis` reminder + link | **PASS** | `F.kl_div` toy 2×4 lesson cell 38 (walkthrough 39) + gradient probe 40/41, before production cell 42; soft-target toy cell 15 (walkthrough 16); `F.log_softmax` reminder+link cell 35 → `m09_05_logprob_refinement.ipynb`; `torch.optim.AdamW` reminder+link cell 27 → `../02_training/m02_01_optimizers.ipynb`; all links resolve |
| 5 | Accurate walkthroughs; behavioural claims match stdout and reproduce | **PASS** | **Prior blockers SW-1/SW-2 fixed and re-executed** (below); 136/136 quoted output lines match fresh stdout (112 carry digits); every gotcha re-run reproduces; `<details>` solutions re-executed. Residual wording advisories A2–A4 |
| 6 | Key Takeaway + Micro-Exercise + starter + `<details>` per lesson | **PASS** | cells 17/18/19, 32/33/34, 46/47/48, 60/61/62; 4 `<details>` for 4 lessons |
| 7 | Fresh prose, ASCII diagrams, balanced LaTeX, PDF fidelity | **PASS** | spot-checked b2 pp. 292–297, 300–305, 324–329: 671B teacher, 12,000 MATH problems / 107 MB JSON / four keys, hard-vs-soft, chat-wrap rationale, answer-only CE, validation-loss-over-checkpoints all faithfully represented in fresh wording; listing 8.2's `format_distilled_answer`/`"Missing non-empty…"` no longer copied (different names, `<reason>` tags, own message); 4 ASCII flow diagrams (cells 6, 20, 35, 49); LaTeX balanced (cell 35: 28 `$`, 2 display pairs; cell 48: 1 inline pair) |
| 8 | `get_artifacts_dir`, `get_device`, `FAST_DEMO=True` + valid else | **PASS** | fixture cell 4, checkpoint cell 58 under `get_artifacts_dir`; `DEVICE = get_device()`; no network/urllib/hf/`sys.path`/`os.chdir`/absolute paths/`.cuda()`; `else:` executes end-to-end (14.7 s, disclosed fixture-bound — A1) |
| 9 | Ownership; promoted module/test match `INTERFACES.md`; ruff+pytest; wrap-up equality | **PASS** | module signatures match `INTERFACES.md` §`book2/distill.py` exactly; ruff clean; 23 pytest passed; wrap-up cells 64/66 executed with inline-vs-module equality; module imported only at cell 64, after the inline build |
| 10 | `books/` + governance untouched; `artifacts/tmp/<id>/` cleaned | **PASS** | `books/`, `pyproject.toml`, `uv.lock`, `AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `scripts/` mtimes 12-12 (predate both author windows); no `artifacts/tmp/m09_08_distillation`; `PROGRESS.md`/`book2/__init__.py` mtimes attributable to concurrent render/integrator (A6) |

**Overall: 10/10 PASS — advisory wording items only.**

## Rubric-5 evidence: prior blocking items re-executed

**SW-1 — old cell 39 `> **Watch out:**` "the other quietly detaches the student" — FIXED.**
The false clause is gone. Cell 39 now ends by pointing at the new executed cell 40, and cell 41
states the true behaviour: "the student sits in `target`, and PyTorch differentiates `target` as
well, so the student is not detached". QA re-ran the exact notebook tensors:

```text
correct KL(teacher || student): 0.1914 | student grad norm: 0.1946
swapped KL(student || teacher): 0.2019 | student grad norm: 0.2519
swapped student still has a gradient: True
target argument receives a gradient: True | norm: 2.0494
```

So the corrected explanation reproduces, including the fact that `F.kl_div` back-propagates into
its `target` argument — the objective is wrong, the gradient path is not severed.

**SW-2 — old cell 12 "`Qwen3Model` would reject the config instead of silently reshaping" — FIXED.**
The sentence is deleted. The revision also *added* an executed demonstration supporting the
adjacent claim: cell 13 builds `Qwen3Model(dict(student_config, vocab_size=VOCAB - 1))` and forwards
it, printing `mismatched vocab logits: (1, 4, 136)`; cell 14 reads that output correctly. Cell 14's
remaining "shape error" warning was re-executed:
`F.kl_div` over 136-vs-137 logits raises
`RuntimeError: The size of tensor a (137) must match the size of tensor b (136) at non-singleton dimension 2`.

### Cross-checked numbers (≥ 8 required; 12 families listed)

| Quoted (cells) | Fresh executed stdout |
| :--- | :--- |
| `records: 10`, four keys (4/5) | identical; 137 = 8 special + 129 words re-measured |
| `vocab size: 137`, `prompt ids (first 8): [2, 6, 43, …]`, prompt 23, answer 12 (9/10) | identical |
| student 15728, teacher 64128, `4.08`, table `(137, 24)` (13/14) | identical |
| `too long: positions 0..64 exceed context_length 64` (13/14) | identical |
| teacher probs `0.7634…`, runner-up `0.1703`, entropy `0.7459` (15/16) | identical (recomputed; ln 5 = 1.6094) |
| `examples: 10`, lengths 42/50/77 at index 9, answers 21/26/54 (23/24) | identical |
| `kept: 9`, `dropped lengths: [77]`, train 6 / val 3, ranges 42–51 / 44–49 (25/26) | identical |
| teacher `first loss: 5.1222`, `last-60 average: 0.0425`, `teacher steps: 720` (28/29) | identical (120×6, ln 137 ≈ 4.92) |
| `kl batchmean: 0.1914`, `reduction='mean': 0.0478`, `-1.4283` (38/39) | identical (0.1914/4 = 0.0478) |
| `hard only 22.8536`, `soft only 40.5523`, `mixed 31.7029`, T-sweep 22.8424/40.5523/32.1304 (42/43) | identical; derived raw KL 22.8424/10.1381/2.0082 → strictly falling while T² grows |
| baseline/after `23.8579 → 8.3279`, agreement `0.0000 → 0.3881`, best epoch 6 = 6.3946, `70.7 KB` (72391 B), 18 tokens (52–58) | identical |
| module check `2.356429`, `1.571790`, `2.727117`, `completion tokens: 24` (64–66) | identical |

### Gotchas re-executed (all reproduce)

cell 10 `<unk>` silent mapping (`[1] -> <unk>`) · cell 13/14 context-window `ValueError` and
vocab-mismatch shapes · cell 22 double-wrap adds 5 tokens · cell 24 filter on max not average
(54 includes EOS; 23+53+1 = 77 > 64) · cell 29 `trainable teacher params: 0` (verified
`count_parameters(trainable_only=True)` semantics) · cell 31 hard cap (module test: greedy loop runs
exactly to the cap with no EOS) · cell 37 `ignore_index defaults to -100: True` and the tied-head
echo (QA: tied unshifted CE 0.0039 vs untied 5.1141) · cell 39/41 KL traps · cell 43 temperature
trade-off · cell 45 stale gradients (`optimizer.step()` keeps `.grad`; 25 of 25) · cell 59
teacher-forced vs free-running (18-token generation stops before the 24-token recorded answer,
i.e. EOS mid-answer). `<details>` solutions 19, 34, 48, 62 re-executed and match their expected
output blocks (0.0003/0.2; masked 22 / supervised 25; entropies 0.6721/1.1098, 1.1674/1.3139,
1.3332/1.3685; best epoch 6 / 6.3946 / 8.3279 / gap 1.9333).

## Advisories (non-blocking)

- **A1 (rubric 8, cells 1–2, 20, 58)** — the `FAST_DEMO=False` branch runs end-to-end (14.7 s,
  exit 0) but is still fixture-bound (10 records, tiny stand-in pair) and its stand-in student
  emits 256 `assistant` tokens; this is disclosed in cells 1–2 and matches cell 31's cap warning.
  Prior A1 partially addressed (cap 4096→256; cell 1 comment corrected). No action required.
- **A2 (cell 12 wording)** — "`n_heads` and `head_dim` must multiply back to [`emb_dim`]" overstates
  the model contract: QA re-executed `Qwen3Model(emb_dim=24, n_heads=2, head_dim=8)` → builds and
  forwards to `(1, 3, 137)` with `q_proj (16, 24)` / `o_proj (24, 16)`, and M6.6's faithful
  Qwen3-0.6B config is `emb_dim 1024 / 16 heads / head_dim 128`. Both notebook configs satisfy the
  equality and the cell prints it, and no rejection claim remains, so this is prose precision only;
  recommend "are chosen so that" over "must".
- **A3 (cell 51)** — the warning's testable core reproduces (zeroing after `backward()` leaves the
  weights unmoved), but its flourish "a loop that prints a falling loss while the weights stay
  frozen" does not: QA measured a constant loss `[2.0, 2.0, 2.0]` for a frozen model. Recommend
  "a loop that looks like training".
- **A4 (cell 10)** — `prompt length: 23` matches stdout, but the itemised breakdown ("four words of
  question") is imprecise: the problem contributes 18 tokens; 3 chat markers + `user` + 18 +
  `assistant` = 23. Counts are advisory under rubric 5.
- **A5** — clean-host runtime 14.8 s; under simultaneous multi-agent load the same notebook took
  57.3 s (identical digest). Capacity note only.
- **A6 (rubric 10)** — `PROGRESS.md` (14-12 12:14:32) and `book2/__init__.py` (13-12 07:51:02)
  mtimes fall outside/after the author's window and belong to the concurrent progress/integrator
  jobs; no `m09_08` row and no `distill` export, so no content violation (prior A7 confirmed).

## VERDICT: PASS

Both prior blocking items are resolved by re-execution, not by wording alone: the false
"detach" clause is gone and the replacement claims reproduce exactly (SW-1), and the false
`Qwen3Model`-rejection claim is deleted while the adjacent vocabulary-mismatch claim is now
demonstrated by an executed cell (SW-2). Execution is clean, deterministic, and under budget;
lessons, micro-lessons, anatomy, promoted module/test, links, offline/device hygiene, and
scratch/governance hygiene all pass. Remaining items are advisory wording only.
