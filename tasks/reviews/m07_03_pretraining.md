# QA Review — `m07_03_pretraining` (M7.3 Cross-Entropy, Perplexity, and Pretraining)

- **Task:** `m07_03_pretraining` · module M7 · book `b1` · PDF pages 150–172 (printed 128–150)
- **Notebook:** `07_llm_pipeline/m07_03_pretraining.ipynb` (74 cells: 45 Markdown / 29 code, kernel `llm-reasoning-lab`)
- **Author of this attempt:** `author-wf22-m07_03_pretraining` (in_progress 2026-12-13T00:08:26Z → review 00:19:05Z; manifest `last_duration_sec: 639.0`)
- **QA reviewer:** `qa-wf22-m07_03_pretraining` (fresh: `author_history[-1] = author-wf22…`; claim 2026-12-13T00:23:08Z → `in_review`)
- **Promoted module / test:** `src/from_scratch_lib/book1/training.py` · `tests/book1/test_training.py`
- **PDF slice audited:** `b1` pp. 150–172 (§5.1 evaluating generative text, §5.2 the training loop, loss-curve discussion; 8,043 extracted words) — matches the manifest and the four required lessons.
- **Write scope used:** refreshed notebook outputs (`nb_tool.py execute`, the one write QA is allowed) + this report. **No** notebook prose/code, `src/`, `tests/`, `books/`, governance or `__init__.py` edits; **no** `git`. Full-mode harness and scratch lived in `artifacts/tmp/qa_m07_03_full/` and `artifacts/tmp/qa_m07_03_probe/`, both **deleted** before this report (repo left with only the pre-existing `artifacts/tmp/m08_02_qa/` from another session).
- **QA session duration:** **756 s** measured at transition (claim 2026-12-13T00:23:08Z → 2026-12-13T00:35:43Z), dominated by the 504 s `FAST_DEMO=False` end-to-end proof.

This attempt fixes exactly the two cell-3 defects of the previous review (B1 `CORPUS_URL` 404, B2 full path reusing the fast fixture) and changes nothing else; both fixes were re-executed and measured below.

---

## 0. Verdict summary

| | |
| :--- | :--- |
| **Rubric score** | **10 / 10 PASS** |
| **Fast-path runtime** | **10.0 s** (wall 11.39 s), offline forced **9.6 s** (wall 10.73 s), exit 0 |
| **Full-path runtime** | **504.4 s** (wall 505.6 s), exit 0, `FAST_DEMO=False` end-to-end |
| **`VERDICT`** | **PASS → `ready_to_integrate`** |

---

## 1. Mechanical results

### 1.1 Execution — rubric 2

```
uv run python scripts/nb_tool.py execute 07_llm_pipeline/m07_03_pretraining.ipynb --device cpu --timeout 60
EXECUTED …\07_llm_pipeline\m07_03_pretraining.ipynb in 10.0s (device=cpu, timeout/cell=60s)
exit code 0        WALL_SECONDS 11.39      # includes `uv` start-up
```

Offline-forced repeat (`HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY=http://127.0.0.1:9`, `NO_PROXY=""`):

```
EXECUTED … in 9.6s   exit code 0   WALL_SECONDS 10.73
```

29/29 code cells executed (counts 1–29, monotonic), **0 tracebacks**, **0 error outputs**, `tracebacks: 0`,
**6× headroom** under the 60 s budget. The repeated run reproduced every quoted value, so the page is deterministic.
The two intentional failures are caught and printed as one-line stdout (cell 16 → 17 `RuntimeError`, cell 28 → 29 `tensor(False)`), which `STYLE_GUIDE.md` allows because each is a specific `except RuntimeError` with an explanation.

### 1.2 Schema — rubric 1

```
uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_03_pretraining.ipynb --require-executed
PASS 07_llm_pipeline\m07_03_pretraining.ipynb (kernel=llm-reasoning-lab, code=29, cells=74)   exit 0
```

`nbformat` 4.5, `kernelspec.name = llm-reasoning-lab`, `language_info.name = python`; round-trips through `json.load` (no raw-JSON corruption).

### 1.3 `stats --json` snapshot — rubric 3

```json
{
  "total_cells": 74,
  "markdown_cells": 45,
  "code_cells": 29,
  "markdown_words": 8109,
  "avg_words_nontrivial_markdown": 180.2,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 29,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "07_llm_pipeline\\m07_03_pretraining.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

### 1.4 Depth floors — independently re-counted from the cell list

| Floor | Required | Measured |
| :--- | ---: | :--- |
| Markdown words, total | ≥ 1600 (4 lessons) | **8,109** (`stats`; 6,171 with fences/inline code stripped) |
| Lesson headings | 4/4 | cells **5** (7.8), **24** (7.9), **33** (7.10), **58** (7.11) |
| Prose words per lesson | ≥ 120 per major concept | **1,456 / 706 / 1,722 / 1,408** (+~300 wrap-up) |
| Code cycles per lesson (md→code→md) | ≥ 2 | **6** (6,9,11,14,16,19) / **2** (26,28) / **10** (34,36,38,41,43,45,47,49,51,53) / **5** (59,61,63,69,71) |
| ASCII diagrams | ≥ 3, ≥ 1 per shape/flow lesson | **3 true diagrams** — **5** (ids→logits→flat loss), **33** (loop order), **58** (two loss curves); plus the shape map in **17** |
| `> **Watch out:**` callouts | ≥ 1 per lesson | **1 / 1 / 2 / 1** — cells **17**, **29**, **48 + 54**, **62** |
| Key Takeaway + Try it yourself | 1 per lesson | **21, 30, 55, 65** |
| Starter code cells | exactly 1 per lesson | **22, 31, 56, 66** — each exactly `# Your code here` |
| `<details>` solutions | ≥ 1 per lesson (+ wrap-up) | **23, 32, 57, 67** + the book-exercise solution in **73** (`details_blocks: 5`) |
| Code-cell length | 5–25 target, 40 hard ceiling | only **cell 3 = 77 lines** exceeds 40; it is 52 lines of triple-quoted corpus *data* with ~20 lines of logic, and cell 4 gives the explicit justification. Next largest: 36 (`cells` 1,34 = 34), 30 (69), 29 (49) |
| Stub markers | 0 | **0** (`stub_markers: []`) |
| Tail lesson not rushed | — | 7.11 = 1,408 words, 5 code cells, diagram, gotcha, exercise |

---

## 2. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` PASS after the final (offline) execution — 74 cells / 29 code, exit 0; `nbformat` 4.5; kernel spec + display name correct. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s when `requires_fast_demo` | **PASS** | **10.0 s** (wall 11.39 s), exit 0; offline-forced **9.6 s** (wall 10.73 s), identical outputs; 29/29 cells, `tracebacks: 0`, no error outputs. |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stubs, no >40-line undigested wall | **PASS** | 4/4 lessons at cells 5/24/33/58; prose 1,456/706/1,722/1,408 words; code cycles 6/2/10/5; 3 diagrams + shape map; 5 gotchas; `stub_markers: []`. Only cell 3 (77 lines) exceeds 40 and is justified in cell 4 as fixture data. |
| 4 | Every `owned_gap_api` micro-taught before production use; every `referenced_gap_api` reminder + resolving link | **PASS** | **`F.cross_entropy`** md **8** → toy **9** `(3,4)/(3,)` → walk **10**, before first production use **16**. **`.flatten(0, 1)`** md **13** + shape table → toy **14** `(2,3,5)→(6,5)`, `flatten(1)→(2,15)` → walk **15**, before **16**. **`nn.CrossEntropyLoss`** md **18** → toy **19** (same scalar, `reduction="none"`) → walk **20**; its only later use is the wrap-up exercise **73**. **`perplexity`** md **25** → helper+toy **26** (`exp(5.4116)=224`) → walk **27**, before production **28** / **61**. Referenced **`.view`** reminder+link in **0** and **15** → `../part0_pytorch_foundations/02_tensors.ipynb` **exists**; **`torch.optim.AdamW`** reminder+link in **0** and **40** → `../02_training/m02_01_optimizers.ipynb` **exists**. No API is first introduced inside a model-building cell. |
| 5 | Every non-starter code cell followed by an accurate walkthrough; claims about executed behaviour/output match stdout; reproducing gotchas | **PASS** | All **25/25** non-starter code cells are immediately followed by Markdown (1→2, 3→4, 6→7, 9→10, 11→12, 14→15, 16→17, 19→20, 26→27, 28→29, 34→35, 36→37, 38→39, 41→42, 43→44, 45→46, 47→48, 49→50, 51→52, 53→54, 59→60, 61→62, 63→64, 69→70, 71→72). Automated ledger: **27/27** quoted ` ```text ` fences are substrings of the refreshed stdout; the other 8 fences are 3 ASCII diagrams (5, 33, 58) and 5 solution/exercise "Expected output" blocks, all **re-executed byte-exactly** (§4). All gotchas re-ran and reproduce (§5). Advisories A1–A3 are wording precision, not behavioural contradictions. |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | 7.8: **21 / 22 / 23**; 7.9: **30 / 31 / 32**; 7.10: **55 / 56 / 57**; 7.11: **65 / 66 / 67**; plus the wrap-up book exercise with its own `<details>` solution in **73**. `starter_code_cells: 4`, `details_blocks: 5`. |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | Prose vs `b1` pp. 150–172: **1 shared 6-gram** ("there is only one validation batch"), **0 shared 7/8/10/12-grams** over 5,932–5,958 candidate n-grams. Diagrams at **5/33/58** (+17). LaTeX balanced: inline `$` pairs in **2** (4), **5** (6), **24** (4); display `$$` pair in **24** (2) — all even and renderable. The synthetic corpus (*The Cartographer's Lantern*) is original, not the book's *The Verdict*. |
| 8 | Artifact I/O uses `get_artifacts_dir()`; device uses `get_device()`; `FAST_DEMO = True` and the faithful `else:` both valid when required | **PASS** | Fast path offline, 9.6 s (§1.1). **`FAST_DEMO=False` executed end-to-end: 504.4 s, exit 0** (§3): cell 3 prints `characters: 20479`, `vocabulary size: 50257`, `tokens: 5145`, `first 8 tokens: 'I HAD always thought Jack Gis'`; the `CORPUS_URL` underscore slug resolves (real fetch → 20,479 bytes) and an old synthetic copy cached under the full-mode name is detected and replaced. Fast and full assets have distinct filenames (`the-verdict-fast.txt` / `the-verdict.txt`), so a warm fast fixture can never masquerade as the real story. All artifact I/O goes through `DATA_DIR = get_artifacts_dir("fixtures/book1_pretraining")`; `DEVICE = get_device()` printed `cpu`; no `.cuda()`. |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, match inline | **PASS** | `ruff check` → `All checks passed!` (exit 0); `pytest tests/book1/test_training.py` → **30 passed in 2.94s** (exit 0). Signatures match `INTERFACES.md` §`book1/training.py` including `num_batches: int \| None = None` and `max_new_tokens: int = 50`. Wrap-up **69** → `batch loss / loader average / evaluation pair: True`; **71** → `training losses agree: True`, `validation losses agree: True`; both also `True` in full mode. Only `training.py` (23:28:40Z) and `test_training.py` (23:29:21Z) were written during the wave-21 author window; this attempt changed only the notebook. |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | Books predate the author claim (b1/b2 2026-12-11T13:42Z, dl 2026-12-12T07:43Z); `AGENTS.md` 07:52Z, `STYLE_GUIDE.md` 18:13Z, `INTERFACES.md` 16:47Z, `CURRICULUM.md` 07:51Z, `pyproject.toml`/`uv.lock` 07:52Z, `scripts/` ≤ 08:04Z — all before the 00:08:26Z claim. `src/from_scratch_lib/book1/__init__.py` 23:23:26Z (Integrator-owned, untouched by this task). No `artifacts/tmp/m07_03_pretraining/`; QA scratch deleted. Pre-existing `artifacts/tmp/m08_02_qa/` belongs to another session (advisory A4). |

**Score: 10/10 PASS — `VERDICT: PASS`.**

---

## 3. B1/B2 re-verification — the previous blocking fixes

The previous review required two cell-3 fixes. Both are present and were measured again.

### 3.1 `FAST_DEMO=False` end-to-end (fresh copy of the notebook, only the flag flipped)

```
uv run python scripts/nb_tool.py execute artifacts\tmp\qa_m07_03_full\m07_03_full.ipynb --device cpu --timeout 600
EXECUTED … in 504.4s (device=cpu, timeout/cell=600s)   exit code 0   WALL_SECONDS 505.6
validate --require-executed: PASS (kernel=llm-reasoning-lab, code=29, cells=74)   tracebacks: 0
```

| Cell | Full-mode stdout | Matches book / previous acceptance? |
| ---: | :--- | :--- |
| 1 | `FAST_DEMO: False \| context: 256 \| emb: 768`; `heads: 12 \| layers: 12 \| batch: 2 \| epochs: 10`; `learning rate: 0.0004 \| weight decay: 0.1` | book GPT-2 124M config, `lr=0.0004`, `weight_decay=0.1` (PDF p.171) ✔ |
| 3 | `characters: 20479` · `vocabulary size: 50257` · `tokens: 5145` · `first 10 ids: [40, 367, 2885, …]` · `first 8 tokens: 'I HAD always thought Jack Gis'` | **previous acceptance criteria met exactly**; the real *The Verdict*, not the 2,349-char synthetic story ✔ |
| 6 | `parameters: 162410496`; `logits: shape=(2, 256, 50257)` | 124M-class GPT-2 ✔ |
| 34 | `split at character 18431`; `train windows: 18 \| val windows: 2`; `train batches: 9 \| val batches: 1` | loader built from real text ✔ |
| 51 | 18 evaluation points, train loss `9.899 → 0.769`, val loss bottoms `6.207` then rises `6.454`; fluent samples by epoch 10 | same shape as the book's 9.781→0.391 / 9.933→6.452 overfit run ✔ |
| 61 | `final training loss: 0.5532…`, `final validation loss: 6.4249…`, perplexity `1.7389…` / `617.05…` | consistent ✔ |
| 69 / 71 | `batch loss / loader average / evaluation pair: True`; `training losses agree: True`, `validation losses agree: True` | module ≡ inline in full mode too ✔ |

### 3.2 `CORPUS_URL` and the stale-fixture path (branch probe, verbatim cell-3 code)

A probe directory under `artifacts/tmp/` was pre-seeded with the **synthetic** story under the full-mode name
(an old fast fixture) and the cell-3 branch executed with `FAST_DEMO=False`:

```
CORPUS_URL: https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt
stale detected & replaced: True
characters: 20479      first 40: 'I HAD always thought Jack Gisburn rather'
is real story (starts with 'I HAD'): True
vocabulary size: 50257   tokens: 5145   first 8 tokens: 'I HAD always thought Jack Gis'
```

So the URL resolves (**HTTP 200**, 20,479 bytes) and `stale = … == CORPUS_TEXT` forces the download instead of silently training on the synthetic story. The repo fixtures were not modified by any QA run (`the-verdict-fast.txt` 2,389 bytes / `the-verdict.txt` 20,479 bytes; mtimes 05:39:50Z / 05:40:13Z unchanged). Probe and full-mode copies deleted afterwards.

---

## 4. Claim ledger — quoted numbers re-measured (≥ 8 required)

Every quoted ` ```text ` fence was compared programmatically with the refreshed stdout (**27/27 matched**); a second full replay of all 29 code cells reproduced every printed value a third time (deterministic). Representative cross-checks:

| Cell | Claim | Measured |
| ---: | :--- | :--- |
| 2 → 1 | `torch: 2.15.0+cpu`, `device: cpu`, `context: 16`, `emb: 32`, `heads: 4`, `layers: 2`, `batch: 8`, `epochs: 8`, `lr 0.005`, `wd 0.1` | identical |
| 4 → 3 | `characters: 2349`, `vocabulary size: 224`, `tokens: 514`, `first 10 ids: [16, 9, 2, 160, 12, 11, 187, 122, 200, 47]`, `first 8 tokens: "The Cartographer ' s Lantern In the low"` | identical |
| 7 → 6 | `parameters: 40064`; `logits: shape=(2, 16, 224)`; `logit range: -1.778 .. 2.137` | identical; `count_parameters(model) = 40064` |
| 10 → 9 | `tensor([0.1584, 0.2131, 0.8390])`, `1.1879571676254272` (manual = functional) | identical |
| 12 → 11 | `average log probability: -5.436712265014648`, `5.436712265014648`; `1 / 224 = 0.00446` | identical; `1/224 = 0.004464…` |
| 17 → 16 | `(2,16,224) → (32,224)`, `(2,16) → (32,)`, `5.436712265014648` vs `5.43671178817749`, `5.429139137268066`, `RuntimeError: Expected target size [2, 224], got [2, 16]` | identical, error text character-for-character |
| 20 → 19 | `nn.CrossEntropyLoss: 5.429139137268066`, `reduction='none': (32,) \| mean: 5.429139614105225` | identical |
| 27 → 26 | `5.411645889282227`, `223.99996948242188`, `224`, `227.9529266357422`, `20.08553695678711`, `1.0` | identical; `ln(224)=5.411645…`, `exp(3)=20.08553695678711` |
| 29 → 28 | `(32,)`, min `4.154595375061035`, max `6.462391376495361`, `227.95303344726562`, `266.5135498046875`, `tensor(False)` | identical |
| 35 → 34 | `characters: 2349 \| split at character 2114`, `28` / `3` windows, `3` / `1` batches, `(8,16)`, shift `True` | identical (`int(0.9*2349)=2114`; `28−24=4` dropped) |
| 39 → 38 | `5.537055651346843`, `5.68042516708374`, clamped estimate identical | identical |
| 42 → 41 | `AdamW`, `29` parameter tensors, `1` group, `lr: 0.005`, `weight decay: 0.1` | identical |
| 48 → 47 | `5.5422892570495605` vs `5.529126803080241`, `identical: False`, `4` dropped windows | identical |
| 52 → 51 | `Ep 1/2/4/6/7` lines `5.411/5.624 … 3.717/5.292`; `tokens seen: [128, 768, 1408, 2048, 2688]`; both loss lists; both epoch samples | identical, verbatim |
| 54 → 53 | `-12.0 / -24.0 / -12.0` | identical; `2·(2−5)·2 = −12` |
| 60 → 59 | `evaluations: 5`, `5.411`, `3.717`, `lowest val loss: 5.236 at evaluation 2`, `5.292` | identical; `linspace(0,8,5)[2] = 4` |
| 62 → 61 | `3.4642037550608316`, `5.339157581329346`, `31.951011657714844`, `208.33712768554688`, `3.6578418413798013`, `3.4772467613220215`, `True` | identical; `exp(3.4642…)=31.9510…` |
| 64 → 63 | trained sample string, `new tokens: 30` | identical |
| 70 → 69 | `evaluated model mode after the checks: train` + three `True` | identical |
| 72 → 71 | `Ep 1 (Step 000000) 5.490/5.628`, `Ep 1 (Step 000002) 5.425/5.611`, `inline loss pair: [5.49, 5.425]`, `3` vs `2` lists | identical |
| 73 → executed | wrap-up numbers (`1.1879571676254272`, `5.436712265014648`/`5.43671178817749`, the `RuntimeError`, `5.411645889282227`, `223.99996948242188`, `227.9529266357422`, `266.5135498046875`, `5.411→3.717`, `5.236→5.292`, `−12.0→−24.0`, `3.4642037550608316`, `5.339157581329346`, `31.951011657714844`, `208.33712768554688`, `3.6578418413798013`, `3.4772467613220215`) | all match executed stdout |

**Solution/exercise blocks re-executed in a fresh replay namespace: 5/5 byte-exact** — cells **23**
(`flattened targets: (32,)` …), **32** (`perplexity now: 227.95`, `20.09`), **57**
(`step 0: loss 25.000, parameter 0.000` / `step 1: loss 24.010, parameter 0.100`), **67**
(`loss gap: 1.875`, `perplexity ratio: 6.521`; and `exp(1.875) = 6.5198` ≈ 6.521 as stated), **73**
(`function/manual/sum ÷ 3: 1.1879571676254272`, `True`).

---

## 5. Gotcha / behavioural claim re-execution

| Cell | Claim | Independent measurement | Result |
| ---: | :--- | :--- | :--- |
| 17 | un-flattened `(B,T,V)` logits raise `RuntimeError: Expected target size [2, 224], got [2, 16]` | re-ran `F.cross_entropy(logits, demo_targets.to(DEVICE))` → identical text | ✔ reproduces |
| 13/15 | `flatten(1)` merges token+vocab axes, so `cross_entropy` no longer has a class axis | `F.cross_entropy(logits.flatten(1), targets_flat)` → `ValueError: Expected input batch_size (2) to match target batch_size (32).` (the cell quotes no message) | ✔ reproduces |
| 29 | `torch.isclose` returns a tensor printed `tensor(False)`, still usable in `if` | `type` = `Tensor`, `repr` = `tensor(False)`, `bool()` = `False` (no exception) | ✔ reproduces |
| 48 | two passes over the shuffled `drop_last` loader differ on a frozen model; 4 windows dropped | untrained `5.5422892570495605` / `5.529126803080241`; trained model spread `0.006245`; `28 − 3·8 = 4` | ✔ reproduces |
| 54 | without `zero_grad()` `.grad` accumulates `−12 → −24`, clearing restores `−12` | re-ran toy: `−12.0 / −24.0 / −12.0`, toy loss `9.0`, gradient `2·(2−5)·2 = −12` | ✔ reproduces |
| 62 | `train()` vs `eval()` on the same split differ (dropout), so quoted evaluations must be in `eval()` | same-batch dropout effect **0.10451** (`train()` 3.65576 vs `eval()` 3.55125) vs shuffled data-noise **0.01629** — dropout dominates, direction and remedy exact; the absolute wording "not noise from the data" is over-stated because cell 61's two numbers also span different shuffles → **A1** | ✔ core reproduces (wording advisory) |

---

## 6. Promoted module / test — rubric 9 detail

```
uv run ruff check src/from_scratch_lib/book1/training.py tests/book1/test_training.py
All checks passed!                          exit 0
uv run pytest tests/book1/test_training.py
30 passed in 2.94s                          exit 0
```

`INTERFACES.md` §`book1/training.py` vs the live module:

| Contract item | Expected | Measured |
| :--- | :--- | :--- |
| `calc_loss_batch` | `(input_batch, target_batch, model, device) -> Tensor` | identical; flattens both sides into `F.cross_entropy`; `ValueError` for non-2-D / mismatched batches |
| `calc_loss_loader` | `(data_loader, model, device, num_batches: int \| None = None) -> float` | identical; `no_grad`; clamps `num_batches`; `float("nan")` for an empty loader |
| `evaluate_model` | `(model, train_loader, val_loader, device, eval_iter) -> tuple[float, float]` | identical; `eval()` → measure → `train()`; `no_grad` |
| `train_model_simple` | `(model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter, start_context, tokenizer, max_new_tokens: int = 50) -> tuple[list[float], list[float]]` | identical, default `50`; order `zero_grad → forward → backward → step`; returns the two lists |
| notebook wrap-up | module ≡ inline | cells **69/71**: `batch loss: True`, `loader average: True`, `evaluation pair: True`, `training losses agree: True`, `validation losses agree: True` — re-executed by QA (fast **and** full mode) with the same result |

The module is typed, docstring-documented, and the test file pins shapes, empty-loader behaviour, gradient flow,
`no_grad`, dropout/`eval()` restoration, determinism, argument validation, the `context_length`/`pos_emb` fallback and
the exact interface signatures.

---

## 7. Offline, device, artifacts, links

- **Offline fast path:** proven by re-executing all 29 cells with every proxy pointing at `127.0.0.1:9` and `NO_PROXY=""` → exit 0 in 9.6 s with all outputs reproduced. The only network primitives in code are inside the `else:` branch of cell 3 (`import urllib.request` + one `urlopen`) and `get_gpt2_encoding()` inside the `else:` of the tokenizer choice; neither is reachable when `FAST_DEMO=True`.
- **Fixtures:** `artifacts/fixtures/book1_pretraining/the-verdict-fast.txt` (2,389 bytes → **2,349 chars**, the original *The Cartographer's Lantern*) and `…/the-verdict.txt` (**20,479 chars**, the real *The Verdict*). Both live under `get_artifacts_dir()`. QA runs did not alter either file.
- **Device/seed:** cell 1 calls `set_seed(123)`, `DEVICE = get_device()`, prints `torch: 2.15.0+cpu` / `device: cpu`; cells 6/41/51 reseed before model construction; batches move with `.to(DEVICE)` (3, 16, 36, 41, 63). Static scan: absolute paths **0**, bare `except:` **0**, `sys.path` **0**, `os.chdir` **0**, `.cuda()` **0**, `requests` **0**.
- **Links:** 10 of 11 relative links resolve, including every prerequisite and both gap-API owner notebooks. The only unresolved link is the forward pointer in cell 73 to `m07_04_decoding.ipynb` (task `m07_04_decoding` is `queued` with that exact `notebook_path`) → advisory **A2**.

---

## 8. Advisories (non-blocking)

1. **A1 — cell 62 gotcha attribution is absolute.** "The difference is not noise from the data — it is the randomness of the dropout masks": cell 61 compares two passes over `train_loader`, which is `shuffle=True`/`drop_last=True`, so a small data component is present too. Measured on the trained model: dropout-only (same batches) **0.10451**, shuffled data-noise **0.01629** — dropout dominates, so the actionable advice ("quote evaluations in `eval()` mode") is correct, but the sentence should say "mostly". Next prose pass only.
2. **A2 — forward link.** Cell 73 → `m07_04_decoding.ipynb` not authored yet (accepted wave convention, same as `m07_02`/`m06_05`).
3. **A3 — two prose-precision nits (no fix required).** Cell 12: "exactly what `F.cross_entropy` returns for this row" — the values differ by `4.77e-07` (`5.436712265014648` vs `5.43671178817749`); cell 17 immediately qualifies it as "to within `0.0001`" and explains the float32 cause. Cell 48: "it moves in the third decimal" — the quoted two passes moved `0.0132` (second decimal), while the trained model moved `0.0062` (third decimal); the substantive claim (frozen model, different partitions → different loss) reproduces.
4. **A4 — pre-existing `artifacts/tmp/m08_02_qa/`** from another session. This task's own scratch is clean; the leftovers should be swept by the Orchestrator.
5. **A5 — manifest timing is misleading.** `last_duration_sec: 639.0` for a page whose fast path executes in 10.0 s (author bookkeeping). QA reports 10.0 s.
6. **A6 — cell 3 is 77 lines**, above the 40-line ceiling, because it carries a 52-line corpus fixture; cell 4 justifies this explicitly. If the house style prefers, the story could move to a fixture file — optional, and not a rubric failure given the justification.
7. **A7 — full-mode cost.** `FAST_DEMO=False` takes **504.4 s** on this CPU (within the `--timeout 600` per-cell budget, and the guide only budgets fast mode). Informational for anyone re-running the faithful branch.

---

## 9. Verdict

**VERDICT: PASS — 10/10 rubric points.**

The previous attempt's two blocking defects are fixed and were re-measured: `FAST_DEMO=False` now runs **end-to-end in 504.4 s, exit 0**, prints the real corpus (`characters: 20479`, `vocabulary size: 50257`, `tokens: 5145`, `first 8 tokens: 'I HAD always thought Jack Gis'`), the corrected `CORPUS_URL` returns HTTP 200 / 20,479 bytes, and the stale-synthetic-fixture guard forces the download instead of reusing the fast asset. The fast path remains offline (9.6 s forced-offline, 10.0 s normal) with **27/27** quoted fences, **5/5** byte-exact solution blocks and all six gotchas reproducing; the four lessons are fully built (1,456/706/1,722/1,408 prose words, 6/2/10/5 code cycles, 3 diagrams, 5 callouts, Key Takeaway + exercise + starter + `<details>` each), all four owned gap APIs have toy-tensor micro-lessons before first use and both referenced APIs carry resolving links, prose is original against `b1` pp. 150–172 (0 shared 7/8/10/12-grams), and the promoted module matches `INTERFACES.md` signature-for-signature, passes `ruff` and **30/30** `pytest`, with the wrap-up proving module ≡ inline in both fast and full mode. Only wording-level advisories remain (A1–A3).

**Transition:** `in_review → ready_to_integrate` with this report and the measured QA duration.

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m07_03_pretraining` | **PASS** | Markdown cells [0, 15] only (2 of 74) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | None blocking |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_03_pretraining.ipynb --require-executed` → PASS.
- Rewrites (2 links): `part0_pytorch_foundations/02_tensors.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb`; labels `.view` (cell 0) and `1.0 Tensors, computation graphs, and gradients` (cell 15).
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `.view` (owner `m01_01_neuron_classification`) reminder + link at cells 0 and 15; `torch.optim.AdamW` (owner `m02_01_optimizers`) link to `../02_training/m02_01_optimizers.ipynb` preserved (cells 0, 40).
- Preservation: All pre-existing non-M0 links preserved (including `m02_01`, `m06_04`, `m07_02`, `m07_04`).
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
