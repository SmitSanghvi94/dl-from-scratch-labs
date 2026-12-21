# QA Review — `m02_04_schedules_debugging`

**Notebook:** `02_training/m02_04_schedules_debugging.ipynb`
**Title:** M2.4 Learning-Rate Schedules and Debugging
**Reviewer:** `qa-wf11-m02_04_schedules_debugging` (independent: `author_history[-1]` = `author-wf11-m02_04_schedules_debugging`)
**Task status on entry:** `review` → claimed `2026-12-12T16:13:54Z` → `in_review`
**This is the second QA pass.** The prior report (qa-wf10) failed rubric 5 with 8 numbered fixes; this review re-measures every one of those items from scratch, in a fresh process, and re-audits the other nine rubric rows.
**PDF slice audited:** `b1` pages 335–343 (printed 313–321, Appendix D "Adding bells and whistles to the training loop")

---

## 1. Mechanical checks (all re-run by QA)

| Check | Command | Result |
| :--- | :--- | :--- |
| Execute | `nb_tool.py execute 02_training/m02_04_schedules_debugging.ipynb --device cpu --timeout 60` | **PASS** — **9.2 s** kernel-reported (10.69 s wall incl. process start), under the 60 s budget |
| Validate | `nb_tool.py validate ... --require-executed` | **PASS** (`kernel=llm-reasoning-lab, code=27, cells=70`) |
| Stats | `nb_tool.py stats ... --json` | see JSON below |
| Read outputs | `nb_tool.py read-outputs` | 0 tracebacks, 0 `error`, 0 `stderr`; 23/27 code cells emit output (3 starter stubs + 1 function-definition cell are intentionally silent) |
| nbformat | raw JSON inspection | `nbformat=4`, `nbformat_minor=5`, kernelspec `llm-reasoning-lab` |
| Ruff | `ruff check src/from_scratch_lib/book1/schedules.py tests/book1/test_schedules.py` | **PASS** — "All checks passed!" |
| Pytest | `pytest tests/book1/test_schedules.py -q` | **PASS** — 23 passed |
| Scratch cleanup | `artifacts/tmp/m02_04_schedules_debugging/` | **absent** (`artifacts/tmp/` empty) |
| Link resolution | every relative `](...)` in the notebook | **11/11 targets exist on disk** (0 broken) |

`stats --json` snapshot (measured this pass):

```json
{
  "total_cells": 70,
  "markdown_cells": 43,
  "code_cells": 27,
  "markdown_words": 10786,
  "avg_words_nontrivial_markdown": 250.8,
  "details_blocks": 4,
  "starter_code_cells": 3,
  "executed_code_cells": 27,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "02_training\\m02_04_schedules_debugging.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

**Measured runtime: 9.2 s (kernel) / 10.69 s (wall).** Budget: 60 s.

---

## 2. Rubric scorecard (10 rows)

| # | Rubric item | Verdict | Evidence (cell-indexed) |
| ---: | :--- | :---: | :--- |
| 1 | Valid nbformat v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` PASS; `nbformat=4/5`, kernelspec `llm-reasoning-lab`; 70 cells = 43 md + 27 code; 0 `error` outputs |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s when `requires_fast_demo` | **PASS** | All 27 code cells executed, **9.2 s** kernel / 10.69 s wall; 0 tracebacks; no `stderr` |
| 3 | Every `required_lessons` present with full incremental depth; no rushed tail; no stub markers; no >40-line code wall | **PASS** | Exact headings at **cell 5** (`## 2.17 Learning-rate warmup`), **cell 26** (`## 2.18 Cosine decay and schedules`), **cell 45** (`## 2.19 Gradient clipping and a training-debug checklist`); md words per lesson **2 972 / 2 697 / 2 731** (balanced, no tail rush); total 10 786 md words (floor 2 000); longest code cell **32 lines** (cell 38), next 29 (cells 1, 6) — under the 40 ceiling; 0 stub markers |
| 4 | Every `owned_gap_apis` has a toy-tensor JIT micro-lesson before production use; every `referenced_gap_apis` has a reminder + working link | **PASS** | `optimizer.param_groups`: md **13** → toy code **14** → reading md **15**, before production loop **19**; warmup: md **5/16** → plan code **17** → reading md **18**, before run **19**; cosine decay: md **27** → toy code **28** → reading md **29**, before `warmup_cosine_lr` **30**; `clip_grad_norm_`: md **46** → toy code **47** → reading md **48**, before substantive use **49** (previewed in the 2.18 recipe at cell 38 and flagged in md 37 — see observations). `torch.optim.AdamW` / `.step` reminded in **cell 0** with links that resolve (`m02_01_optimizers.ipynb`) |
| 5 | Every non-starter code cell followed by an accurate line-by-line walkthrough whose cited shapes/numbers match stdout, with a concrete gotcha | **PASS** | Every code cell has a following reading/walkthrough cell (8+9 both read in md 10); **23** `> **Watch out:**` callouts; **every** prior-failure claim re-executed and reproduced (see §3); **100 of 124** fenced output lines match stdout verbatim, and the remaining 24 are 3 ASCII diagrams + 5 `<details>` expected-output blocks that all reproduce exactly when run (§3.3) |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | 2.17: md **23** (Key takeaway + Try it yourself) → starter code **24** → details md **25**. 2.18: md **42** → starter **43** → details md **44**. 2.19: md **61** → starter **62** → details md **63**. Totals: 3 starter cells, 4 `<details>` blocks (3 lesson solutions + wrap-up exercises) |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | **0 of 11 509** notebook 7-word shingles appear in the PDF slice (2 476 words; 2 284 shingles) → no verbatim reuse; 3 fresh ASCII diagrams, one per lesson (**cells 5, 26, 45**); LaTeX balanced: every cell with math has even `$$`, even single `$`, zero brace delta (cells 5, 10, 26, 27, 31, 42, 45, 48) |
| 8 | Artifact I/O via `get_artifacts_dir()`; device via `get_device()`; `FAST_DEMO = True` + faithful `else:` both valid | **PASS** | Cell 1: `set_seed(123)`, `DEVICE = get_device()`, prints `torch: 2.15.0+cpu` / `device: cpu`, `FAST_DEMO = True`, syntactically valid `else:` whose values match the book exactly — block 256, emb 768, batch 2, 15 epochs, warmup 27, peak 5e-4, min 1e-5, eval 5 (PDF pp. 336–337, 342); corpus via `get_artifacts_dir("fixtures/m02_04_schedules_debugging")`; no absolute paths, no `sys.path`, no `os.chdir`, no `.cuda(`; the single URL appears only inside the non-executed `else:` branch (cell 3) → offline-safe |
| 9 | Strict file ownership; promoted module/test match `INTERFACES.md`, pass ruff + pytest, and match the inline implementation | **PASS** | `schedules.py`: `WarmupCosineSchedule.__init__(optimizer, warmup_steps, total_steps, min_lr=0.0, base_lr=None)`, `step() -> float`, `get_last_lr() -> list[float]`; `train_with_schedule(model, train_loader, val_loader, optimizer, scheduler, device, num_epochs, eval_freq, eval_iter, grad_clip=1.0)` — names, order and defaults match `INTERFACES.md`; ruff clean, 23/23 pytest pass; wrap-up cells **65/67** prove the library equals the inline code (`rate sequences identical: True`, `train losses identical: True`, `val losses identical: True`, `max train gap: 0.0`, `parameters identical: True`). Ownership: this author's window is `15:12:26Z–15:27:45Z`; `schedules.py`/`test_schedules.py` mtimes are `19:24/19:26` local (= wf10's window), i.e. **unchanged by this author** — only the notebook was revised; `common.py`, `scripts/`, `pyproject.toml`, `INTERFACES.md` untouched |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned; no duplicate Markdown | **PASS** | Books mtimes `11-12 19:12` / `12-12 13:13` (predate the author window); governance mtimes ≤ `16:34` (AGENTS 13:22, STYLE 16:34, INTERFACES 13:23, CURRICULUM 13:21, pyproject/uv.lock 13:22); `artifacts/tmp/m02_04_schedules_debugging/` absent; **0 duplicate Markdown sentences** across cells; QA used only its own `artifacts/qa_scratch/` and deleted it (see §6) |

**Score: 10 PASS / 0 FAIL → overall PASS.**

---

## 3. Re-execution of every gotcha / behavioural / expected-output claim

All measurements were taken in a **fresh Python process** (not the notebook kernel) with the same seed (`123`) and the same fixture. The replay reproduced cell 38's train losses **bit-for-bit** (`[3.7912, …, 2.3068]`), which proves the replay is faithful.

### 3.1 The eight items from the prior FAIL — all now reproduce

| Prior fix | Cell (this pass) | Prior false claim | **Measurement this pass** | Status |
| :--- | ---: | :--- | :--- | :---: |
| 1. clip never fires | **39** (md) | "its threshold never fires on this small model" | `clip fired on updates: [0,1,2,3,4,5,6,7,8,9,11,14,23,47]`, `clip count: 14 of 48`, `max pre-clip norm: 1.628`; argmax recomputed = **update 23** (`1.6280165910720825`) → the "at update 23" attribution is true; first five norms `[1.1327, 1.2906, 1.108, 1.1358, 1.2336]` all > 1.0 | **FIXED** |
| 2. exercise answer says update 24 | **44** (details) | "update 24 is the first of the six below 0.01" | Six printed points re-measured exactly: `0.001667, 0.010000, 0.010000, 0.006357, 0.002506, 0.001000`; text now says **update 0** is the first below `PEAK_LR` and that update 24 is the first *decay-phase* point of the six | **FIXED** |
| 3. clip at exact norm called a no-op | **63** (details) | `clip at 5.0: 5.0 | grad: [3.0, 4.0]` | Re-ran: `max_norm=10.0 -> 5.0 | grad: [3.0, 4.0]`; `max_norm=2.5 -> 5.0 | grad: [1.5, 2.0]` — exact match (the exercise's `5.0` case was removed from lesson 2.19 and moved to Exercise A, where the sub-ulp shrink is now taught) | **FIXED** |
| 4. window-twice gotcha | **9/10** | "return `window` twice … every shape assertion passes" | Re-ran both bug classes: `same slice twice` → `(4, 16)/(4, 16)`, shape check `True`, `inputs equal targets: True` (and it trains silently: logits `(4, 16, 34)`, CE `3.9845`); `whole window twice` → `(4, 17)/(4, 17)`, shape check `False`. The gotcha is now written around the genuinely shape-invisible variant | **FIXED** |
| 5. "five increments do not sum" | **18** (md) | five increments do not sum to 0.01 | Re-ran: `increments: [0.001667 ×5]`, `distinct gap values: 4`, `smallest 0.0016666666666666661 | largest 0.001666666666666667`, `adding the stored increment 6 times: 0.01 | equals PEAK_LR: True`. Text now states the chain "also lands exactly on the peak" | **FIXED** |
| 6. "exactly the same size update" | **60** (md) | broken model gets exactly the same update | Re-ran: `max_update=1.108e-03` (sane) vs `6.234e-04` (broken) → ratio `1.777`; `0.1108 × 0.01 = 1.108e-03` and `0.06234 × 0.01 = 6.234e-04`; only the clipped **norm** (0.5 / total step 0.005) is equal. Text now says exactly this | **FIXED** |
| 7. grad-norm column description | **52** (md) | "keeps growing … then slowly shrinks" | Re-ran quadratic: clipped pre-clip norms `1998 → 1995 → 1992 → 1989 → 1986 → 1983` (monotone **down**); unclipped `1998 → 63936` (monotone up). Text now describes the two runs moving in opposite directions | **FIXED** |
| 8. "falls from 0.01 to 0.001" | **39** (md) | rate falls 0.01 → 0.001 "alongside" the whole run | Cell 38's first 8 rates reproduced; text now says it climbs `0.001667 → 0.01` over updates 0–5 (checkpoints at updates 0 and 4 with rates `0.001667`/`0.008333`) and only the remaining 42 decay | **FIXED** |

### 3.2 Every other behavioural claim re-run this pass

| Cell | Claim | Measurement |
| ---: | :--- | :--- |
| 10 | `93` train / `10` val windows; `24`/`3` batches; `TOTAL_STEPS 48`; `(4,16)` tensors; `'chapter 0. the s'`; last start `1472`, needs `1489` of `1504` | printf match: `windows: 93 train / 10 val`, `batches: 24 train / 3 val`, `TOTAL_STEPS: 48`, `decoded first row: 'chapter 0. the s'`, `last window start: 1472 \| needs token 1489 of 1504` (16-char decoded string verified) |
| 12 | `2722` params = `34×32=1088` + `16×32=512` + `32×34+34=1122` | arithmetic re-computed: 1088+512+1122 = 2722 ✓; `flatten(0,1)` → `(64,34)` ✓ |
| 18 | unrounded increment `0.0016666666666666668` | `0.01/6 = 0.0016666666666666668` ✓ |
| 20 | "six of forty-eight is 12.5 %", `last loss: 1.3614` | `6/48 = 0.125` ✓; stdout `last loss: 1.3614` ✓ |
| 22 | first update "6× larger than intended" | `0.01 / 0.0016666666666666668 = 6.0` ✓ |
| 27/29 | `m(0.25)=0.853553`, `m(0.5)=0.5`, `m(0.75)=0.146447` | stdout exact ✓ |
| 31 | 42 decay updates / 41 intervals; denominator `48-1-6=41` | `47-6+1 = 42`, intervals `41`, denominator `41` ✓ |
| 39 | 12 evaluations at updates `0,4,…,44`; last point update 44 not 47; `3.7912 → 2.3068`; `3.7778 → 2.3157` | eval grid recomputed = `[0,4,8,12,16,20,24,28,32,36,40,44]`; stdout exact ✓ |
| 41 | short schedule climbs again after the floor | stdout 16 rates exact; `0.001 → 0.001446 → … → 0.009554` ✓ |
| 48 | `[3,4]` → `[0.6,0.8]`, norm `1.0`; no-gradient param returns `0.0` | stdout exact ✓ |
| 50 | `0.5/1.1327 ≈ 0.4414`; largest single gradient `0.1108 ≠ 0.5` | `0.5/1.1327 = 0.44146` ✓; stdout ✓ |
| 52 | `2×(1−1000) = −1998`; step `1.5×1998=2997` → `2998.0`; divergence to `1021953024.0`; clipped walk `2.5→10.0`, loss `998001.0→983072.25` | stdout exact; arithmetic re-computed ✓ |
| 55 | three traces start `3.837`; `18.11` on first update with and without clipping; only `lr=0.01` falls `3.837 → 2.936` | stdout exact ✓ |
| 60 | `8.8825/1.1327 = 7.84` ("nearly eight"); ratio `1.777` | recomputed `7.8437` and `1.7774` ✓ |
| 66 | `cos(pi*p/2)**2` "can differ in the last bit" from `0.5*(1+cos(pi*p))` | measured: **25 of the 42** decay multipliers differ in the last bit (e.g. p=1/41 → `0.9941402118901743` vs `0.9941402118901742`) — the caution reproduces |
| 69 | wrap-up summary numbers (`0.001667 → 0.01`, 48 rates ending `0.001`, `1.1327 → 0.5`, `18.11` twice, `loss=3.8367 … weight_norm=39.974` vs `loss=89.5548 … weight_norm=174.429`) | every number matches the corresponding stdout block |

### 3.3 The five non-executed "Expected output" blocks — all re-run and exact

| Cell | Block | Re-run result |
| ---: | :--- | :--- |
| 25 | 3-step vs 6-step plan | `step 0/1/2` and `3-step finishes on the peak: True` — **exact match** |
| 44 | six update rates | `update 0=0.001667, 5=0.010000, 6=0.010000, 24=0.006357, 36=0.002506, 48=0.001000` — **exact match** |
| 63 | clip at 10.0 / 2.5 | `5.0 / [3.0, 4.0]` and `5.0 / [1.5, 2.0]` — **exact match** |
| 69 Ex. A | clip at 6.0 / 5.0 | `clip at 6.0: 5.0 | grad: [3.0, 4.0]`; `clip at 5.0: 5.0 | grad: [2.9999993, 3.999999]` — **exact match** (raw float32 `2.9999992847442627 / 3.9999990463256836`, scale `0.99999976`; the sub-ulp shrink is explained via `max_norm/(total_norm+1e-6)`) |
| 69 Ex. B | 12-step plan | `first: 0.000833 | last: 0.01 | count: 12` — **exact match** |

---

## 4. Quoted-number cross-check (≥ 8 required; **> 40** independently verified)

All of the following were re-read from captured stdout or recomputed by QA and match the Markdown exactly:

`1672` characters · `34` vocabulary · `(1672,)` ids · `1504 + 168` split · `93/10` windows · `24/3` batches · `48` `TOTAL_STEPS` · `(4,16)` inputs/targets · `'chapter 0. the s'` (16 chars) · `1472` last start / token `1489` of `1504` · `(4,16,34)` logits · `3.8367` initial loss · `3.5264 = ln(34)` · `2722` params (`1088+512+1122`) · `(64,34)` flatten · `[0.5, 0.05]` param-group edit · warmup `[0.001667 … 0.01]` · increment `0.0016666666666666668` · `4` distinct gaps · `0.853553 / 0.146447` multipliers · `0.00765` (update 20) / `0.004308` (update 30) · `0.001` floor · `42` decay updates / `41` intervals · `12` evaluations at `0…44` · `3.7912 → 2.3068` train / `3.7778 → 2.3157` val · `14 of 48` clipped · `1.628` max at update `23` · `1.1327` → `0.5` clip · `0.1108` largest gradient · `0.5/1.1327 = 0.4414` · `998001.0 → 1021953024.0` divergence · `2.5 → 10.0` clipped walk · `18.11 / 25.646 / 26.687 / 2.936` AdamW traces · `39.974 / 174.429` weight norms · `8.8825/1.1327 = 7.84` · `1.777` update ratio · `6/48 = 12.5 %` · book's `27` warmup steps / `15` epochs / `20 %` (b1 p. 337) · book's `peak 5e-4` / `min 1e-5` / `eval_freq 5` / `n_epochs 15` (b1 p. 342) · Ex. B `0.000833 / 0.01 / 12`.

---

## 5. Originality, PDF fidelity, and offline behaviour

- **Originality:** 0 shared 7-word shingles between the notebook's 11 509 markdown shingles and the PDF slice's 2 284 (2 476 words). No copied sentences, captions, or exercise wording. The three ASCII diagrams are fresh, hand-labelled art rather than reproductions of figures D.1/D.2.
- **PDF fidelity (spot-checked equations/concepts):**
  - Linear warmup (§D.1, p. 336–337): notebook's `peak · (s+1)/warmup_steps` is a deliberately explained variant (`+1` avoids a zero-rate first step); the "20 % of the run → 27 warmup steps in a 15-epoch schedule" claim matches p. 337 (`int(0.2 * total_steps)` prints **27**).
  - Cosine decay (§D.2, p. 338–339): `min_lr + (peak−min_lr)·½(1+cos(πp))` matches the book's formula; the notebook's `TOTAL_STEPS − 1 − WARMUP_STEPS` denominator is an explained improvement that makes the floor exact at the final update.
  - Gradient clipping (§D.3, p. 339–341): L2 norm definition, `max_norm=1.0`, the `1/5` scale-factor example and the in-place `.grad` rescaling all match.
  - Full-scale configuration (p. 336, 342): `else:` branch block 256, emb 768, batch 2, 15 epochs, `warmup_steps=27`, `peak_lr=5e-4`, `initial_lr=min_lr=1e-5`, `eval_freq=5` — all faithful, with the same variable names feeding the same code path.
- **Offline:** the only network reference in the whole notebook is the `urllib.request` download inside the **non-executed** `else:` branch (cell 3). `FAST_DEMO=True` writes and re-reads a deterministic 1 672-character fixture under `get_artifacts_dir()`; execution produced identical numbers with no network.
- **Device seeding:** `set_seed(123)` precedes every random initialisation; `DEVICE = get_device()`; `torch: 2.15.0+cpu` / `device: cpu` printed; no hardcoded `.cuda()`.

---

## 6. Ownership / hygiene audit

- **This author's window:** claim `15:12:26Z` → `review` `15:27:45Z` (local 20:42–20:57). Inside it, only `02_training/m02_04_schedules_debugging.ipynb` was revised (all 8 prior fixes are prose/expected-output and one new bug-demo code cell). `src/from_scratch_lib/book1/schedules.py` (`19:26`) and `tests/book1/test_schedules.py` (`19:24`) are timestamped inside **wf10's** window and are unchanged by this author — consistent with a rubric-5-only revision.
- `src/from_scratch_lib/common.py`, `scripts/`, `pyproject.toml`, `uv.lock`, `INTERFACES.md`, `CURRICULUM.md`, `AGENTS.md`, `STYLE_GUIDE.md` untouched. `book1/__init__.py` still contains no `schedules` export (Integrator's job; its `21:43:48` mtime is a concurrent Integrator action during this QA pass, not this author's edit).
- `books/` mtimes predate the task (`11-12 19:12`, `12-12 13:13`); `artifacts/tmp/m02_04_schedules_debugging/` absent.
- QA wrote only `tasks/reviews/m02_04_schedules_debugging.md`, refreshed notebook outputs via the permitted `nb_tool.py execute`, and kept all scratch scripts under `artifacts/qa_scratch/` — **deleted before transitioning**.

---

## 7. Non-blocking observations (no fix required to pass; recommended for a future revision)

1. **Cell 44 wording (precision):** "the first *decay-phase* point below the peak is update 24 at `0.006357`" is true **among the six printed points**, but globally update 7 is already below the peak (`warmup_cosine_lr(7) = 0.0099868 < 0.01`). Adding "of these six" would remove the ambiguity.
2. **Cell 10 wording (precision):** "93 non-overlapping windows cover it" and "reads `24` rather than `93 / 4`". Measured: 93 windows cover 1 489 of the 1 504 training tokens (a 15-token tail is unused), and `93/4 = 23.25`, so the honest contrast is "24 rather than 23 whole batches". The following paragraph already states the `1472 + 16 + 1 = 1489` bound, so the reader is not misled.
3. **Cell 38 previews `clip_grad_norm_` one lesson before its JIT micro-lesson (cells 46–48).** The preview is a single recipe line and is explicitly flagged in cell 37 ("Clipping is the next lesson's subject, so here it belongs to the recipe rather than to the discussion"); the toy-tensor micro-lesson still precedes every substantive use (cells 49, 51, 54). Judged acceptable.
4. **`INTERFACES.md` annotation drift:** the module declares `grad_clip: float | None = 1.0` where `INTERFACES.md` says `grad_clip: float = 1.0`. Backward-compatible widening (default unchanged; the notebook passes `1.0`), exercised by the tests; flagged for the Integrator rather than as a failure.
5. **Filler words:** "simply" ×4, "just" ×7 (STYLE_GUIDE §1 discourages filler; improved from the prior pass's 6 "simply").
6. **Prior-report numbers superseded:** the prior report's stats snapshot (69 cells / 26 code / 10 097 words) is stale — this pass measures **70 cells / 27 code / 10 786 words** after the added bug-demo cell 9.

---

## VERDICT: PASS

All ten rubric points pass. Rubric 5 — the sole failure of the previous round — is now clean: all eight prior defects are fixed and **reproduce exactly**, the previously false "expected output" blocks (cells 25, 44, 63, 69) all match an independent re-run to the printed digit, the clip-fired attribution (14 of 48, max 1.628 at update 23) is measured true, and 100 of 124 quoted output lines match stdout verbatim (the other 24 being ASCII art plus solution blocks that reproduce). Structure, depth, required lessons, gap-API micro-lessons, per-lesson anatomy, originality, offline fixture, device seeding, link resolution, promoted module/test fidelity (ruff + 23 pytest passes, wrap-up exact-agreement checks), ownership, and scratch hygiene all pass.

**Runtime: 9.2 s (kernel) / 10.69 s (wall).** Transitioning to `ready_to_integrate`.

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 02_training\m02_04_schedules_debugging.ipynb (kernel=llm-reasoning-lab, code=27, cells=70)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 27/27 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 11/11 relative links resolve |
| Rewritten link labels | **PASS** — `07_training_loop` -> **1.3 Loss, gradients, and the first learning step**; `.step()` moved from the old M2.1 link to **1.3** (M1.1 owner); `04_autograd` -> **1.0 Tensors, computation graphs, and gradients**; `06_data_loaders` -> **1.8 Training an MLP on handwritten digits**; `05_neural_networks` -> **1.3**; `03_computation_graphs` -> **1.7 Softmax and cross-entropy for many classes**. All headings verified verbatim |
| Referenced gap APIs | **PASS** — `.step` (owner `m01_01_neuron_classification`, §1.3) has a reminder + resolving owner link in cell 0; non-M0 `torch.optim.AdamW` (owner `m02_01_optimizers`) link preserved |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

