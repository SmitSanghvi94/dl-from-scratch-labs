# QA Review — `m07_08_lora` (attempt 3, final)

**Task:** M7.8 Parameter-Efficient Fine-Tuning with LoRA
**Notebook:** `07_llm_pipeline/m07_08_lora.ipynb` · **Promoted module:** `src/from_scratch_lib/book1/lora.py` · **Tests:** `tests/book1/test_lora.py`
**Reviewer:** `qa-m07-08-final2` — fresh: `author_history[-1] = author-recheck-m07-08` (author is not the reviewer)
**Date:** 2026-12-14 · **Attempt:** 3 / max 3 · **Claim:** `in_review` at 2026-12-14T11:04:34Z
**Source slice:** `b1` PDF pages 344–358 = printed 322–336 (verified: PDF p.344 first printed number `322`, PDF p.358 `336`, offset +22)
**Review runtime:** **11.5 s** notebook (tool) / **12.73 s** wall clock for the final `execute --device cpu --timeout 60`; full audit ≈ 35 min
**Environment:** Python 3.12.12 (`uv`), torch 2.15.0+cpu, `datasets` 5.2.0, CPU only

## VERDICT: PASS

**10 / 10 PASS.** The three blocking items from attempt 2 are fixed, and I re-verified every
one of them independently rather than trusting the hand-off:

| Prior blocking item | Fixed at | Independent re-verification (this round) |
| :--- | :--- | :--- |
| **F5** — cell 71 clone/detach/`state_dict` claims contradicted measurement (rubric 5) | probe cell **71** (18 lines), walkthrough **72** | Fresh-process probe reproduces all seven quoted lines: `clone` owns its storage and keeps its graph link; `detach()` shares storage and is not a copy; `state_dict()` returns detached **references** that share storage, so writing through one mutates the parameter. Prose in cell 72 now states exactly those roles. ✅ |
| **F6** — cell 57 `load_dataset("sms_spam")` died under `datasets` 5.2.0 (rubric 8) | `else:` branch cell **57**, doc markdown **56** | Network-verified the exact branch expression `load_dataset("ucirvine/sms_spam", split="train")` under `datasets` 5.2.0: 5574 rows, columns `sms`/`label`, coding `0=ham`/`1=spam` (4827/747), balanced 1494 → split `1045 / 149 / 300`, train labels `528/517`, test `151/149`, example and `words 1 to 95` — **exactly** the numbers the debugger recorded for the full-branch run. Fast fixtures restored afterwards (`140/20/40`). ✅ |
| **F7** — cell 90 claimed inline `rank=0` "fails later inside a matmul" (rubric 5) | probe cell **91** (14 lines), walkthrough **92** | Independent probe reproduces `(8, 0)`/`(0, 8)`, the single `Initializing zero-element tensors is a no-op` warning, `forward` `(2, 8)`, output `== base(x)`, `0` trainable adapter entries, and `backward()` completing without error — i.e. a **silent zero-width no-op, never a matmul failure**. Prose in cell 92 now describes that measured behaviour. ✅ |
| **Upstream escalation** — `INTERFACES.md` said `A ~ N(0, 1/rank)` | governance fix, not an author edit | `INTERFACES.md` l.282 now reads "`A` is initialized with `torch.nn.init.kaiming_uniform_` and `B` with zeros (the book's Listing E.5 convention)"; module, test, notebook and `b1` p.351 agree. Prior escalation resolved; no module change needed. ✅ |

Everything else is strong and was re-executed from scratch: 36/36 code cells run in **11.5 s** on
CPU with **0 tracebacks**, `validate --require-executed` passes, all four `required_lessons` are
taught at depth, all five `owned_gap_apis` have toy micro-lessons before production use,
`ruff` is clean, **21 pytest cases** pass, the promoted module matches the inline implementation,
and **156 quoted output lines across 27 cells** were checked against fresh stdout with zero
mismatches. All five `<details>` solutions replay to their exact "Expected output".

---

## Measured runtime

| Item | Value |
| :--- | :--- |
| `nb_tool.py execute --device cpu --timeout 60` (final) | **11.5 s** notebook (tool), **12.73 s** wall clock |
| `nb_tool.py execute` (first QA run) | **10.4 s** notebook, **11.62 s** wall clock |
| `nb_tool.py validate --require-executed` | `PASS 07_llm_pipeline\m07_08_lora.ipynb (kernel=llm-reasoning-lab, code=36, cells=94)` |
| Tracebacks / error outputs | **0** / **0** |
| Longest code cell | **38** lines (cell **1**, setup; cell 46 = 38, cell 74 = 37) — **no cell > 40** |
| `ruff check` module + test | `All checks passed!` |
| `pytest tests/book1/test_lora.py` | **21 passed in 3.39 s** |
| `FAST_DEMO = True` offline path | no network calls, no gated repos, no download; fixtures under `artifacts/fixtures/m07_08_lora/` |
| `FAST_DEMO = False` branch | valid through cell 62: network-verified dataset source + split; full-scale training beyond cell 62 is documented as not host-runnable (≈56 min for cell 74 on this CPU) |

## `stats --json` (final, after the last execution)

```json
{
  "total_cells": 94,
  "markdown_cells": 58,
  "code_cells": 36,
  "markdown_words": 12757,
  "avg_words_nontrivial_markdown": 219.9,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 36,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "07_llm_pipeline\\m07_08_lora.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

## 10-point rubric

All cell indices below are **0-based** indices into the 94-cell notebook.

| # | Check | Result | Evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → PASS (94 cells, 36 code, correct kernel); notebook outputs refreshed only by `nb_tool execute` |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s | **PASS** | 36/36 executed cells, **11.5 s** notebook / **12.73 s** wall, `tracebacks: 0`; the only `try/except` are the deliberate `RuntimeError` probes in cell 19 and the `ValueError` probe in cell 90 |
| 3 | All 4 `required_lessons`, full incremental depth, no stubs, no >40-line wall | **PASS** | `7.26` cell 3, `7.27` cell 12, `7.28` cell 24, `7.29` cell 55; 12,757 md words / 219.9 avg; 0 stub markers; 4 starter cells (10/22/53/86); max code cell **38** lines (cell 1) → under 40 |
| 4 | Every `owned_gap_apis` micro-taught before production use; `referenced_gap_apis` reminder + link | **PASS** | `kaiming_uniform_` **13/14/15** → use 17; `named_children()` **25/26/27** → use 35; `isinstance` **28/29/30** → use 35; `setattr` **31/32/33** → use 35; trainable-only counting **39/40** → production use 48. Referenced: `nn.Linear` reminder+link 12, `requires_grad` 16, `state_dict` 80; all 7 relative notebook links resolve on disk |
| 5 | Walkthroughs accurate; claims about executed output match stdout; gotchas reproduce | **PASS** | 156 quoted lines / 27 cells cross-checked against fresh stdout (0 mismatch); F5/F6/F7 fixed and independently re-run; all 27 `Watch out` callouts audited — 18 demonstrated by an adjacent executed cell, 9 re-run by QA, 2 unexecuted general claims with no stdout contradiction (see Advisories) |
| 6 | Key Takeaway + Micro-Exercise + starter + `<details>` per lesson | **PASS** | KT/Try-it **9 / 21 / 52 / 85**; starters **10 / 22 / 53 / 86**; `<details>` **11 / 23 / 54 / 87** + wrap-up exercise **93** (5 blocks); all five solutions replay to exact expected output |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced LaTeX | **PASS** | Re-read `b1` pp.344–347, 350–352, 353–358: prose is freshly written (harbor corpus, "rank is a ceiling", "close to ln 2"; nothing verbatim); diagrams at cells **3, 6, 12, 24, 55**; 0 odd `$` counts in 58 markdown cells; 0 external URLs; all links relative |
| 8 | `get_artifacts_dir()`, `get_device()`, `FAST_DEMO = True` + faithful `else:` both valid | **PASS** | `FIXTURE_ROOT`/`SPLIT_DIR`/`ADAPTER_PATH`/`FULL_PATH` all via `get_artifacts_dir` (cells **1, 57, 81**); `DEVICE = get_device()` + both prints (cell **1**); `set_seed(123)`; no `.cuda()` / `sys.path` / `os.chdir` / absolute paths. Full branch now loads a valid namespaced SMS source (F6) and keeps the book's scale (GPT-2 124M, rank 16 / alpha 16, 5 epochs, lr 5e-5, wd 0.1, eval 50/5) |
| 9 | Ownership; module/test match `INTERFACES.md`; ruff + pytest; wrap-up equality | **PASS** | `LoRALinear(base, rank=8, alpha=16.0, dropout=0.0)`, `apply_lora(...) -> int`, `mark_only_lora_trainable`, `lora_parameters` match the contract exactly; module imports nothing from the notebook; wrap-up **88 (md) + 89/90 (code)** prints all `True` (`same adapter output`, `same A`, `same zero B`, `same logits after surgery`, `same replacement count`, `two tensors per adapter`, `same trainable total`); ruff clean; **21 passed**; `INTERFACES.md` l.282 now matches (kaiming + zero `B`) |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task>/` clean | **PASS** | Mtime audit: only the owned files changed in this round (`lora.py` 16:10 = debugger docstring fix; notebook 16:50 = QA execute); `AGENTS.md` / `STYLE_GUIDE.md` / `CURRICULUM.md` / `pyproject.toml` / `uv.lock` / `scripts/` still 2026-12-12; `books/b1` untouched; `PROGRESS.md`/`book2/__init__.py` updates at 16:17 belong to the parallel `m09_07` integration, not this task; **`artifacts/tmp/` is empty**; fixtures confined to `artifacts/fixtures/m07_08_lora/`; QA scratch removed |

---

## Rubric-5: the three fixed claims, re-measured

### F5 — cell 71 probe + cell 72 walkthrough (`Reading the starting point`)

Cell 71 is executed and prints exactly the block cell 72 quotes:

```text
clone data_ptr same as source: False
clone after in-place update of source: [1.0, 2.0, 3.0]
detach shares storage with source: True
detached view after the update: [11.0, 12.0, 13.0]
state_dict shares storage with the parameter: True
mutating a state_dict tensor changed the parameter: True
state_dict requires_grad: False
```

My independent fresh-process probe adds the two facts the prose also asserts:

```text
clone data_ptr differs from source: True
clone requires_grad: True | clone grad_fn is not None: True
clone values after source in-place update: [1.0, 2.0, 3.0]
detach shares storage: True
detach requires_grad: False | detach grad_fn: None
detached view after source in-place update: [11.0, 12.0, 13.0]
detach().clone() unaffected: [11.0, 12.0, 13.0] | requires_grad: False
state_dict is not a deep copy: True
```

Every statement in cell 72 matches: `clone()` copies values into fresh storage and keeps the graph
link; `detach()` drops the link but shares storage; `.detach().clone()` is the frozen value copy;
`state_dict()` returns detached references sharing storage, so it is **not** a deep copy. The
practical `BASE_STATE = {name: tensor.detach().clone() ...}` advice is therefore correct for the
first time in this task's history.

### F6 — cell 57 `else:` branch (`An offline stand-in for the SMS collection`)

Network-verified the branch's source under the pinned stack (`uv run python`, `datasets 5.2.0`,
4.45 s including download):

```text
datasets: 5.2.0
raw rows: 5574
columns: ['sms', 'label']
label values: [0, 1]
label counts: {0: 4827, 1: 747}
mapped label counts: {'ham': 4827, 'spam': 747}
balanced rows: 1494
split sizes: 1045 149 300
train labels: {'spam': 528, 'ham': 517}
test labels: {'ham': 151, 'spam': 149}
example: 'U have a secret admirer who is looking 2 make contact with U-find out who they R*reveal who thinks UR so special-call on 09058094594\n'
words per message: 1 to 95
```

These are the exact values in the debugger's full-branch execution record for cell 57
(`rows: 1045 149 300`, `train labels: {'spam': 528, 'ham': 517}`, `test labels: {'ham': 151, 'spam': 149}`),
so the `HfUriError` of attempts 1–2 is gone. The rest of the branch is unchanged and keeps the
book's full scale; only the fast fixtures were left in place (`train/validation/test.csv` =
140/20/40 rows, columns `label`,`text`; `lora_adapters.pt` 68,793 B; `full_model.pt` 711,605 B;
the 548 MB GPT-2 proof download is not present).

### F7 — cell 91 probe + cell 92 walkthrough (`Reading the library comparison`)

The executed probe prints (and cell 92 quotes verbatim):

```text
inline rank=0 matrices: (8, 0) (0, 8)
inline rank=0 kaiming warnings: ['Initializing zero-element tensors is a no-op']
inline rank=0 forward: (2, 8)
inline rank=0 output equals base(x): True
inline rank=0 trainable adapter entries: 0
```

My independent re-run of the same construction (`LoRALinearInline(torch.nn.Linear(8, 8), rank=0)`)
reproduces all five lines and additionally shows that `out.sum().backward()` completes with
`base.weight.grad = None`: there is **no** later matmul exception. Cell 92's replacement text —
"the zero-width product is well-typed and identically zero … the adapter would train nothing,
forever, without a single warning after construction" — is the measured truth, and the library's
`ValueError` half (`rank must be a positive integer, got 0`, cell 90 stdout) is true as well.

---

## Quoted-output cross-check and solution replay

- **Programmatic check:** 27 cells / **156 quoted lines** (shapes, dtypes, losses, accuracies,
  gradients, byte counts, comparison dicts) matched the final stdout exactly — `missing: none`.
  This includes the three rewritten walkthroughs (cell 57→58, 71→72, 91→92).
- **Five `<details>` solutions replayed** in a fresh process after replaying the whole notebook,
  each to its exact expected output:
  - cell 11 → `final loss: 10.715188`, rank `2`, relative error `0.537368`;
  - cell 23 → `1536`, `8320`, `0.1846`, `still a no-op at init: True`;
  - cell 54 → `replaced: 3`, `adapter tensors: 6`, `1536`, `157378`;
  - cell 87 → `3592/7184/14368/28736` of `163912/167504/174688/189056`, shares
    `0.0219/0.0429/0.0822/0.1520`;
  - cell 93 exercise → `trainable: 28448 | total: 644000 | share: 0.0442`; the wrap-up prose
    counts also measure out: attention-only `6144`, GPT-2-style head adapter `544`,
    two-class head adapter `264`.
- **Module-vs-inline:** cells 89/90 compare the promoted module with the inline implementation on
  seeded tensors and print all-`True` dicts; module has argument guards and dropout, inline does
  not, so the comparison uses the shared default (`dropout=0.0`) — correct.

## Gotcha audit (all 27 `Watch out` callouts)

- **18 are demonstrated by the immediately executed cell** (cells 7, 14, 19, 26, 29, 37, 40/41,
  50, 62, 70, 71, 74/76, 78, 81, 83 …): e.g. zero-both-matrices ⇒ `0.0` gradients (cell 7),
  kaiming `shape[1]` bound (14), both matmul messages (19), idempotent second pass (37),
  mask-order counts (41), stale optimizer ⇒ `adapter moved by the step: False` (50),
  `strict=False` key counts (81), merge audit `19 of 54` / `False` / frozen `True` (83).
- **9 were independently re-run this round** and reproduced: `alpha=400` divergence (cell 2:
  loss `0.835 → 2.176` after one step vs `0.835 → 0.693` at `alpha=4`); `named_children()` on
  GPTModel reports only `tok_emb/pos_emb/drop_emb/trf_blocks/final_norm/out_head` (cell 27);
  custom weighted module skipped by the walk (30); `toy.head` absent and `setattr` adds an unused
  module while `out_proj` keeps serving `forward` (33); `("0","2")` hits every Linear named
  `0`/`2` (36); padding id `50256` into a 72-row embedding ⇒ `IndexError` (45); replacing
  `out_head` after adapting leaves `0` adapters (49); pandas shuffle (58, see A5); empty loader ⇒
  `nan` (69).
- **2 are unexecuted general claims with no stdout contradiction:** cell 5 (rank is a ceiling —
  supported by the rank-2 solution's `0.537` error) and cell 2's `alpha=400` hypothetical (now
  measured by QA, direction reproduces). Advisories A1–A7 below.

## Originality and PDF spot-check

- Header cell 0: `**Module:** M7 · The LLM Pipeline`, printed pages `322–336`, PDF pages
  `344–358` — matches `b1` p.344 (`322 APPENDIX E`) and p.358 (`336`).
- `b1` pp.350–352 repeatedly use `torch.nn.init.kaiming_uniform_(..., a=math.sqrt(5))` (Listing E.5,
  annotated "The same initialization used for Linear layers in PyTorch") and `B = zeros` — exactly
  what the module, test, notebook micro-lesson and `INTERFACES.md` now say.
- The book's full-scale numbers (pre-LoRA `46.25/45.00/48.75`, rank 16 / alpha 16, 5 epochs,
  lr `5e-5`, wd `0.1`, eval 50/5) are consistent with the `else:` branch; the notebook no longer
  claims its fixture accuracies are the book's numbers (cell 72 says "the same starting point the
  book reports … On this fixture: 50.00% …").
- Prose, analogies, diagrams and exercises are freshly written; I found no verbatim sentence,
  caption or comment reuse in the pages read.

---

## Advisories (non-blocking; none changes the verdict)

- **A1 (cell 2, style):** "it **simply** needs network access and several gigabytes that this CPU
  host does not have" still contains banned filler "simply"; the host *does* reach the Hub
  (F6 verification downloaded the dataset in 4.45 s). The `alpha=400` sentence is an unexecuted
  hypothetical — QA measured the direction (`0.835 → 2.176` after one step vs `0.835 → 0.693` at
  `alpha=4`), so quoting that measurement would strengthen it.
- **A2 (cell 24, provenance):** "The source chapter answers it by attribute name." `b1` p.352's
  `replace_linear_with_lora` replaces **every** `nn.Linear` unconditionally; the name-targeted walk
  is this course's design. Provenance wording only — no stdout contradiction.
- **A3 (cell 18, wording):** "An input of the wrong width dies **later**" — cell 19 executes the
  wrong-width probe **first**, before the swapped-order probe; both quoted messages are exact.
- **A4 (cell 47, config prose):** "Dropout layers (none are active in the fast configuration, but
  the full configuration has them)" — the `else:` branch sets `DROP_RATE = 0.0` as well, so the
  full path has `Dropout(p=0.0)` modules (present but inactive). Reword to "the full configuration
  has dropout layers (rate `0.0` here, the book uses `0.1`)" if the parenthetical stays.
- **A5 (cell 58, pandas):** two `sample(frac=1.0)` calls without `random_state` in one process do
  differ (re-running the cell changes the CSVs), but `set_seed(123)` seeds NumPy, so a full
  top-to-bottom rerun reproduces them; the claim holds only for cell-level re-execution. Suggest
  wording it that way.
- **A6 (cell 93, exercise narrative):** "the attention-only configuration also reaches high
  accuracy" is still not executed (prior advisory A5). Either run it or soften to a design
  argument.
- **A7 (micro-lesson sizes):** JIT cells 14 (13 lines), 26 (19), 29 (15), 40 (26) exceed the
  STYLE_GUIDE §7 2–8-line target, but each is toy-tensor, immediate, and before first production
  use, so rubric 4 stands; cells 46/74 are 38/37 lines — under the 40 ceiling, above the 25 target.

## Ownership, artifacts, and process

- QA refreshed only notebook **outputs** via `nb_tool execute` (twice); no notebook prose/code,
  `src/`, `tests/`, `books/`, or governance file was edited by QA; no git was used.
- Mtime audit: `src/from_scratch_lib/book1/lora.py` 16:10 (Debugger's docstring-only bound fix,
  inside `owned_files`), `tests/book1/test_lora.py` 14:22 (author window), notebook 16:50 (QA
  execute). `INTERFACES.md` 16:03 predates the Debugger's claim (16:03:12) and is the Orchestrator's
  response to the attempt-2 escalation; its new kaiming sentence is correct.
- `artifacts/tmp/` is empty; fixtures live under `artifacts/fixtures/m07_08_lora/`; QA scratch
  (cell dump, probes, replay script) was kept in `%TEMP%` and removed after the audit.

**Transition:** `in_review → ready_to_integrate` —
`uv run python scripts/task_ctl.py transition m07_08_lora --to ready_to_integrate --agent qa-m07-08-final2 --review-report tasks/reviews/m07_08_lora.md --verified-cmd "qa execute+validate+ruff+pytest+rubric" --duration 12.7`

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m07_08_lora` | **PASS** | Markdown cells [0, 12, 16, 80, 93] only (5 of 94) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | None blocking |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_08_lora.ipynb --require-executed` → PASS.
- Rewrites (8 links): `04_autograd.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb` (§1.0); `05_neural_networks.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb` (§1.3); `08_save_load.ipynb` → `../01_learning/m01_03_regression_batches.ipynb` (§2.4); labels `1.0 Tensors, computation graphs, and gradients`, `1.3 Loss, gradients, and the first learning step`, `2.4 Train, validation, and test splits`, `nn.Linear`, `requires_grad`, `state_dict`.
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `nn.Linear` and `requires_grad` (owner `m01_01_neuron_classification`) reminders + links at cells 0/12 and 0/16; `state_dict` (owner `m01_03_regression_batches`) reminder + link at cells 0 and 80.
- Preservation: All pre-existing non-M0 links preserved (including `m06_04`, `m07_05`, `m07_06`, `m08_01`).
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
