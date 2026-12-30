# QA Review — `m07_07_instruction_tuning`

**Task:** M7.7 Instruction Tuning and Dynamic Batching
**Notebook:** `07_llm_pipeline/m07_07_instruction_tuning.ipynb`
**Promoted module:** `src/from_scratch_lib/book1/instruction.py` · **Tests:** `tests/book1/test_instruction.py`
**Reviewer:** `qa-m07-07-final` (fresh: `author_history[-1] = author-fix-m07-07`, `author_history[-2] = author-wf30-m07_07_instruction_tuning`)
**Date:** 2026-12-14
**Source slice:** `b1` PDF pages 226–271 = printed 204–249 (verified at both ends: PDF p.226 first text line = `204`; PDF p.271 first text line = `249Summary`)
**Attempt:** 2 / max 2 · **Claim:** `in_review` at 2026-12-14T10:05:34Z
**Review runtime:** **13.5 s** notebook / **14.93 s** wall for `execute --device cpu --timeout 60`; full review ≈ 14 min
**Supersedes:** attempt-1 report (`qa-wf30-m07_07_instruction_tuning`, 9/10, F1+F2). This attempt re-measured everything from scratch.

## VERDICT: PASS

**10 / 10 PASS.** The two rubric-5 defects from attempt 1 are fixed and now agree with executed stdout:

- **F1 (cell 29) — fixed.** Cell 29 now reads: *"…their widths are `46`, `54`, and `50` — not one fixed width. … batch `0` tops out at `46`, batch `1` at `54`, and batch `2` at `50`. The training split's longest sequence is `54` tokens and it lands in batch `1`, so the second printed line is the widest one and the batch after it is narrower."* Re-measured by replaying all code cells and iterating `demo_loader`: batch shapes `[(4, 46), (4, 54), (4, 50), (4, 49), (4, 49)]`; training-split `full_ids` lengths are `[37, 37, 46, 46, 45, 45, 54, 50, 50, 50, 49, 49, 49, 40, 48, 48, 46, 46, 49, 46]`, so the maximum `54` is item index 6 → **batch 1**, the second printed line. The statement is now true, and the old self-contradiction is gone.
- **F2 (cell 39) — fixed.** Cell 39 now reads: *"lane `0` sits on input `0` and predicts the token `1`, the second prompt token, which the caller supplied — that is the lane that becomes `-100`. Lane `1` predicts the token `2`, the first answer token, and it is deliberately kept."* Re-derived from the cell's own `toy_batch` and re-run: padded row 0 = `[0, 1, 2, 3, 4, 99]`, pre-mask targets = `[1, 2, 3, 4, 99]`, printed targets = `[-100, 2, 3, 4, 99]`; lane 0 → target `1` (masked), lane 1 → target `2` (kept). The masking rule is now described correctly.

No other rubric item regressed: 29/29 code cells execute cleanly in 13.5 s on CPU, all four lessons are deep and original, all five `owned_gap_apis` have toy-tensor micro-lessons before first production use, every one of the 23 `Watch out` callouts that makes a behavioural claim reproduces (or is a correct statement of semantics), all four unexecuted `<details>` solutions reproduce byte-for-byte, the promoted module matches `INTERFACES.md` and the inline implementation, and `ruff` + **61 pytest cases** are green. Advisory-only observations are in the ADVISORY section and do not affect the verdict.

---

## Measured runtime

| Item | Value |
| :--- | :--- |
| `nb_tool.py execute --device cpu --timeout 60` | **13.5 s** notebook, **14.93 s** wall clock (fresh run by this QA) |
| Tracebacks / unexecuted code cells | **0** / **0** (29 code cells; `tracebacks: 0`) |
| `nb_tool.py validate --require-executed` | `PASS 07_llm_pipeline\m07_07_instruction_tuning.ipynb (kernel=llm-reasoning-lab, code=29, cells=69)` |
| Longest code cell | **29** non-blank lines (cell 01); **0** cells > 40 |
| `ruff check` module + test | `All checks passed!` |
| `pytest tests/book1/test_instruction.py` | **61 passed** in 3.87 s |
| Full replay of all 29 code cells in one namespace | **0** replay failures |
| Unexecuted `<details>` solutions re-run (cells 14/32/44/64) | **4/4 exact match** to their "Expected output" |
| Automated claim checks this review | **162 checks, 0 real failures** (3 initial flags resolved: 1 over-strict column test, 2 expected-output blocks of unexecuted solutions) |

The notebook-time difference vs attempt 1 (9.7 s → 13.5 s) is host load, not a code change: the same cells, same seeded results.

## `stats --json`

```json
{
  "total_cells": 69,
  "markdown_cells": 40,
  "code_cells": 29,
  "markdown_words": 11856,
  "avg_words_nontrivial_markdown": 296.4,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 29,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "07_llm_pipeline\\m07_07_instruction_tuning.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

## 10-point rubric

| # | Check | Result | Evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid nbformat v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → PASS (69 cells, 29 code, kernel `llm-reasoning-lab`); kernelspec `name: llm-reasoning-lab`; only `nb_tool.py execute` wrote outputs |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s | **PASS** | **13.5 s** notebook / **14.93 s** wall; 29/29 code cells executed; `tracebacks: 0`; replay of every cell in one namespace: 0 errors |
| 3 | All 4 `required_lessons` present with full depth; no stubs; no >40-line code wall | **PASS** | Lessons at cells **03** (`7.22`), **15** (`7.23`), **33** (`7.24`), **45** (`7.25`); Markdown words per lesson **1,676 / 2,999 / 1,995 / 3,351** (total 11,856 vs 2,000 floor); non-starter code cells per lesson **4 / 7 / 4 / 8** (tail lesson is the richest, not rushed); 23 `Watch out` callouts; **0** stub markers; longest code cell **29** lines; exactly 4 starter cells (**13 / 31 / 43 / 63**), each a single comment |
| 4 | Every `owned_gap_apis` micro-taught before use; `referenced_gap_apis` reminder + link | **PASS** | `functools.partial` toy **26** → walkthrough **27** → first production use **28** (next use 48); `custom collate_fn` ragged-toy failure **16** → **17**, padding toy **22** → **23**, production **24/28/38**; `dynamic padding` toy **22** → **23** → production **24**; `F.cross_entropy(ignore_index=-100)` toy **34** → **35** → production **38/50**; `torch.nonzero` toy **36** → **37** → production **38**. `DataLoader` reminder + link (cell **15**); `F.cross_entropy` reminder + link (cells **0**, **15**, **33**); **18 local link occurrences, 18 resolve on disk** |
| 5 | Walkthroughs accurate; claims about executed output match stdout; gotchas reproduce | **PASS** | F1/F2 fixed and re-measured (above). 22 quoted output blocks cross-matched to their own cell's stdout; 16+ quoted numbers re-measured; every behavioural gotcha re-run (table below). Remaining differences are prose-only (ADVISORY A1–A7) and do not contradict stdout |
| 6 | Key Takeaway + Micro-Exercise + starter + `<details>` per lesson | **PASS** | KT/Try-it cells **12 / 30 / 42 / 62**; starters **13 / 31 / 43 / 63**; `<details>` **14 / 32 / 44 / 64** + wrap-up book exercises **68** (5 details blocks, balanced open/close); all four solutions re-executed and match their "Expected output" exactly |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced LaTeX | **PASS** | Compared with `b1` pp.228–234 (printed 206–212), 244–250 (222–228), 253–258 (231–235): all explanatory prose is freshly written; shared material is the canonical Alpaca preamble/headers/`### Response:` template and reference code patterns (`format_input`, 85/10/5 split, `partial`, shift-by-one) that the notebook is teaching; **0** `$` characters in Markdown (no LaTeX risk); `#` appears only as the title, 10 `##` lesson/sub-lesson headings; **6** box-drawing diagrams (cells **3** ×2, **15** ×2, **33**, **45** ×2) — ≥1 per lesson, ≥3 total |
| 8 | `get_artifacts_dir()` I/O, `get_device()`, `FAST_DEMO = True` + faithful `else:` | **PASS** | Fixture/results under `get_artifacts_dir("fixtures/m07_07_instruction_tuning")` (cells **4**, **6**, **60**); `DEVICE = get_device()` + `set_seed(123)` + printed `torch:`/`device:` (cell **1**); `FAST_DEMO = True` then `if/else` config (cell **1**); network only in `else:` (cell **6**: single `urlopen`, guarded by `if not DATA_PATH.exists()`), GPT-2 BPE only in `else:` (cell **18**), GPT-2-medium 355M only in `else:` (cell **46**); no `.cuda(`, `sys.path`, `os.chdir`, absolute paths, API keys, or bare `except:`. `else:` faithful to `b1`: 1,100 entries, 50,257 BPE vocab, pad 50,256, GPT-2 medium (`1024/16/24`, ctx 1024), 2 epochs at `5e-5`, `eval_freq=5`, `eval_iter=5`, `allowed_max_length=1024`, 256 new tokens (book pp.246–249, 253) |
| 9 | Ownership; module/test match `INTERFACES.md`; ruff + pytest; wrap-up equality | **PASS** | `InstructionDataset(data, tokenizer)` → `(prompt_ids, full_ids)` with one trailing `<|endoftext|>`; `custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=1024, device="cpu")` — both match `INTERFACES.md` §`book1/instruction.py` literally (re-read module: 409 lines, docstring contract stated, custom `ValueError` validation, copies returned); tests import `from_scratch_lib.book1.instruction` (never the notebook); wrap-up cell **66** asserts list-equality, `torch.equal` on inputs/targets, dtype/device and prints `library agrees with the inline implementation` (all three `True`); `ruff` clean, **61 passed**; `book1/__init__.py` untouched (mtime 14:13:22, before the author's claim at 14:18) — wiring left to the Integrator |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task>/` clean | **PASS** | `books/` mtimes 2026-12-11 19:12 / 2026-12-12 13:13 (untouched); `AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `pyproject.toml`, `uv.lock` all 2026-12-12 (untouched); `PROGRESS.md` 14:15:52 and `src/from_scratch_lib/book1/__init__.py` 14:13:22 both predate the author claim (14:18 local, `08:48:26Z`); this task's author-owned files `instruction.py` 14:28:19 / `test_instruction.py` 14:28:04 fall inside the author's window; QA wrote nothing but refreshed notebook outputs (mtime 15:35:59); `artifacts/tmp/m07_07_instruction_tuning/` **does not exist** (only unrelated `m07_08_lora/` and `m09_07_grpo_stabilization/` scratch from other concurrent tasks); QA scratch kept outside the repo and removed |

---

## Re-run of the two fixed claims (attempt-1 F1 / F2)

### F1 — cell 29, `### Reading the loader` → **now accurate**

Quoted claim (current text):

> "Twenty training entries at `4` per batch make `5` batches, and their widths are `46`, `54`, and `50` — not one fixed width. … The training split's longest sequence is `54` tokens and it lands in batch `1`, so the second printed line is the widest one and the batch after it is narrower."

Measured (fresh execution + independent replay):

```text
demo_loader batches: 5
[(4, 46), (4, 54), (4, 50), (4, 49), (4, 49)]
train split full_ids lengths: [37, 37, 46, 46, 45, 45, 54, 50, 50, 50, 49, 49, 49, 40, 48, 48, 46, 46, 49, 46]
argmax = index 6 -> batch 1 (second batch); w[1] = 54 = max; w[2] = 50 < 54
```

Every clause is true. **F1 closed.**

### F2 — cell 39, `### Reading the masked toy batch` → **now accurate**

Quoted claim (current text):

> "The padded row is `[0, 1, 2, 3, 4, 99]`, so the inputs are the first five ids and the targets are the last five. Before masking, those targets are `[1, 2, 3, 4, 99]`: lane `0` … predicts the token `1`, the second prompt token, which the caller supplied — that is the lane that becomes `-100`. Lane `1` predicts the token `2`, the first answer token, and it is deliberately kept."

Measured from the cell's own `toy_batch` by re-running `custom_collate_inline`:

```text
prompt [0, 1], full [0, 1, 2, 3, 4]  ->  padded [0, 1, 2, 3, 4, 99]
inputs row 0  [0, 1, 2, 3, 4]
targets row 0 pre-mask  [1, 2, 3, 4, 99]
targets row 0 printed   [-100, 2, 3, 4, 99]
lane 0 target 1 -> masked; lane 1 target 2 -> kept (first answer token); 99 at far right kept
row 1  [6, 99, -100, -100, -100];  row 2  [-100, -100, 99, -100, -100]
```

Rows 1 and 2 prose ("one prompt lane, masking `len(prompt)-1 == 0` masks nothing"; "the prompt *is* the whole sequence, two prompt lanes masked, kept `99` at position 2") also match the printed matrix. **F2 closed.**

---

## Gotchas re-executed (every behavioural callout)

| Cell | Claim | Measured result |
| ---: | :--- | :--- |
| 7 | download is 204 KB; `else:` download guarded by existence only | book p.229 states 204 KB; cell 6 has `if not DATA_PATH.exists()` |
| 9 | dropping the empty-`input` guard yields a dangling header that becomes **three** tokens `###`, `Input`, `:` | re-measured with the notebook's own tokenizer: `encode("\n\n### Input:\n") = [2, 28, 11]`, `decode` per id = `['###', 'Input', ':']`; 9 empty-input entries confirmed |
| 11 | `int(0.05 * 24)` is 1, so computing validation that way discards one entry | printed `int(0.05 * 24): 1`; validation length 2 |
| 17 | loader raises `RuntimeError`, `torch.tensor` raises `ValueError`, messages quoted | reproduced verbatim: `each element in list of batch should be of equal size`; `expected sequence of length 5 at dim 1 (got 2)` |
| 23 | `max()` over an empty batch raises `ValueError: max() iterable argument is empty` | reproduced verbatim |
| 25 | the two tensors differ in every column; slicing the same end twice makes them identical | every column vector differs (all 5 columns); double-`[:-1]` tensors `torch.equal == True` |
| 27 | `partial` binds **values**, not names | after rebinding the device variable to `"meta"`, the partial still sent tensors to `cpu`; `triple.keywords == {'factor': 3}` |
| 29 | `drop_last` with `batch_size=8` gives 2 batches and drops 4 rows | `len=2`, `dropped=4`, first shape `(8, 54)` |
| 34/35 | `-100` is `F.cross_entropy`'s default; `-1` dies with `Target -1 is out of bounds.` | `inspect.signature(F.cross_entropy).ignore_index == -100`; losses both `1.1269`; both error strings reproduced verbatim |
| 37 | `torch.nonzero` returns `(N, 1)` `int64` coordinates; flat index differs in shape but both read `5` | `(3,1)` int64; flat `(3,)`; 2-D indexed values `(3,1)`; `targets[rows] = -100` via 2-D index works, as claimed |
| 39 | pad mask first, prompt mask second; swapping is harmless here | swapped-order implementation returns `torch.equal == True` for both tensors |
| 41 | line 5 is the same code path with empty prompts and proves the prompt mask's extra work | same function call `[([], full) …]`: inputs equal, targets `[36, 36, 45, 45]` vs `[10, 10, 12, 12]` |
| 47 | `vocab_size` too small rejects id 20: `token ids must lie in [0, 10)` | reproduced verbatim |
| 49 | `generator=` decouples loader order from the global RNG | `torch.rand(100)` between two identically-seeded loaders; first batches `torch.equal == True` |
| 53 | in-loop eval iterates a shuffling loader, so each estimate sees a fresh permutation | consecutive `next(iter(train_loader))` batches differ |
| 55 | `EVAL_ITER=2` makes consecutive estimates differ | two consecutive evaluations after training: `0.7965` vs `0.7926` |
| 57 | character cut lands inside the prompt: `'on . ### Response : '` (680 vs 197 chars) | reproduced exactly; generated `(1, 77)` int64 = 37 + 40 |
| 59 | forgetting eos truncation leaves a run of `<|endoftext|>` tokens | response ids after the prompt: `[2, 40, 11, 43, 65, 97, 57, 3, 0, 0, … ]` — first eot at index 8, **32** eot ids in 40 slots; `extract_response` removes them all |
| 67 | module default `allowed_max_length=1024` vs inline `64`; omitting the cap still matches on this 46-wide batch | signatures confirmed; omitted-cap tensors `torch.equal == True` (neither cap fires at width 46) |

Semantic (non-conditional) callouts that state behaviour but are not backed by a failing expression were also read against the code: cell 7 cache trap, cell 19 pad-id-as-real-token, cell 21 shared-list invariant, cell 27 rebuild-on-change, cell 35 explicit `ignore_index`, cell 37 mask the tensor you write into, cell 53 shuffled-eval distinction, cell 61 stale response file. Each is a correct statement of this code path.

---

## Quoted numbers re-measured against fresh stdout (≥ 8 required — 19 checked)

| # | Notebook claim | Executed value |
| ---: | :--- | :--- |
| 1 | setup: `torch: 2.15.0+cpu`, `device: cpu`, `FAST_DEMO: True`, `entries: 24 \| batch: 4 \| epochs: 10`, `emb: 32 \| heads: 4 \| layers: 2 \| context: 64`, `lr: 0.005 \| allowed_max_length: 64` | cell 01 stdout, verbatim |
| 2 | `Number of entries: 24`, `Keys of one entry: ['input', 'instruction', 'output']`, `Entries with an empty 'input': 9`, `data[3]` printed verbatim | cell 06 stdout, verbatim |
| 3 | `characters with input: 196`, `characters without input: 156`, `empty-input prompt has '### Input:': False`, `unguarded tail: '\n\n### Input:\n'` | cell 08 stdout, verbatim |
| 4 | `Training set length: 20`, `Validation set length: 2`, `Test set length: 2`, `int(0.05 * len(data)): 1` | cell 10 stdout, verbatim |
| 5 | `vocab size: 154`, `pad token id: 0`, `endoftext encodes to: [0]` | cell 18 stdout, verbatim |
| 6 | `prompt tokens: 27 \| full tokens: 37`, `response tokens (with <|endoftext|>): 10`, `full length range: 37 - 54` | cell 20 stdout, verbatim |
| 7 | `toy batch: shape=(3, 3), dtype=torch.int64, device=cpu`; `batch width: 3 \| dataset width: 5`; `real slots: 6 \| dynamic slots: 9 \| global slots: 15`; `padded row 2: [5, 0, 0]`; `empty batch: ValueError \| max() iterable argument is empty` | cell 22 stdout, verbatim |
| 8 | `toy inputs` / `toy targets` matrices and `row 0 alignment: [(0, 1), (1, 2), (2, 3), (3, 4), (4, 99)]` | cell 24 stdout, verbatim |
| 9 | `without partial: collect_batch() missing 2 required positional arguments: 'pad_token_id' and 'device'`; `train batches: 5`; `batch 0 inputs (4, 46) targets (4, 46)`; `batch 1 … (4, 54)`; `batch 2 … (4, 50)` | cell 28 stdout, verbatim; independent replay widths `[46, 54, 50, 49, 49]` |
| 10 | `two graded targets: tensor(1.1269)`, `same two targets, third masked: tensor(1.1269)`, `identical: True`, `a different sentinel: Target -1 is out of bounds.`, `out-of-range target: Target 5 is out of bounds.` | cell 34 stdout, verbatim |
| 11 | `torch.nonzero(mask).shape: (3, 1)`, `flattened: [1, 3, 4]`, `as_tuple=True: [1, 3, 4]` | cell 36 stdout, verbatim |
| 12 | `toy targets: [[-100, 2, 3, 4, 99], [6, 99, -100, -100, -100], [-100, -100, 99, -100, -100]]` | cell 38 stdout, verbatim (re-derived independently) |
| 13 | `real batch shapes: (4, 46) (4, 46)`, `masked per row: [36, 36, 34, 34]`, `eot kept per row: [1, 1, 1, 1]`, `trainable per row: [10, 10, 12, 12]`, `unmasked trainable per row: [36, 36, 45, 45]` | cell 40 stdout, verbatim |
| 14 | `config: {'vocab_size': 154, …}`, `parameters: 37120`, `vocab too small: token ids must lie in [0, 10)` | cell 46 stdout, verbatim; independent count `37,120` |
| 15 | `train batches per epoch: 5`, `val batches: 1 \| test batches: 1`, `one val batch: (2, 46) (2, 46)` | cell 48 stdout, verbatim |
| 16 | `a random guess costs: 5.037` (ln 154 = 5.0369), `initial train loss: 5.2803`, `initial val loss: 5.3397` | cell 50 stdout, verbatim |
| 17 | `evaluations: 5`, `train losses: [5.106, 3.231, 2.315, 1.63, 1.064]`, `val losses: [5.111, 3.675, 3.214, 3.217, 3.376]`, `last-step batch loss: 1.01`; "best validation value 3.214 at step 20"; "training loss falls monotonically" | cell 54 stdout, verbatim; monotonicity and `min(val)=3.214` re-checked programmatically |
| 18 | `generated token ids: torch.Size([1, 77]) torch.int64`, `prompt ids: 37`, `response header ids: [2, 40, 11]`, `decoded characters: 680 \| prompt characters: 197`, `character slice starts: 'on . ### Response : '` | cell 56 stdout, verbatim (re-generated with the same model) |
| 19 | `test responses: 2`, `non-empty: 2`, `exact matches: 0`, both `gold: … \| model: …` lines, `saved: instruction-data-with-response.json`, `saved keys: ['input', 'instruction', 'model_response', 'output']`; both val answers | cell 60 / cell 58 stdout, verbatim; saved JSON re-read: 2 records, 4 keys |
| 20 | wrap-up: `library items: 20 \| eot id: 0`, three `True` lines, `targets: torch.int64 cpu`, `library agrees with the inline implementation` | cell 66 stdout, verbatim |

Also checked: `full length range 37 - 54` → spread `17`; `item 0 = 37 total / 27 prompt / 10 answer+stop`; `20 entries / 4 per batch = 5 updates/epoch × 10 epochs = 50` updates; `46` width row 0 with `26` prompt lanes masked (`36` masked = `26` prompt + `10` pad). All exact.

---

## Lesson / structure / gap-API evidence

### Required lessons and cycles

| Lesson | Heading cell | Non-starter code cells | MD words | KT / Try-it | Starter | `<details>` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.22 Instruction tuning and data formatting | 3 | 4 (04, 06, 08, 10) | 1,676 | 12 | 13 | 14 |
| 7.23 Dynamic padding with a custom collate function | 15 | 7 (16, 18, 20, 22, 24, 26, 28) | 2,999 | 30 | 31 | 32 |
| 7.24 Masking prompt tokens | 33 | 4 (34, 36, 38, 40) | 1,995 | 42 | 43 | 44 |
| 7.25 Instruction fine-tuning and response extraction | 45 | 8 (46, 48, 50, 52, 54, 56, 58, 60) | 3,351 | 62 | 63 | 64 |

Every non-starter code cell is immediately followed by a Markdown walkthrough that quotes its output; the wrap-up adds Markdown **65**, library check code **66**, walkthrough **67**, wrap-up **68** (with a 3-exercise, freshly worded `<details>` block). No rushed tail: 7.25 carries the training table, the loss reading, the character-cut failure demo, and the extraction/id-slicing fix.

### Gap APIs

- `functools.partial`: cell **26** (toy `scale`/`triple`, `triple.keywords`, `triple.func`) → **27** walkthrough → first production use cell **28**.
- custom `collate_fn`: cell **16** (default-collate failure on ragged lists) → **17**; cell **22** (toy dynamic padding, shape/dtype printed) → **23**; production at **24**, loader integration **28**, masking version **38**.
- dynamic padding: toy **22** → **23** → production **24**.
- `F.cross_entropy(ignore_index=-100)`: toy **34** → **35** → production **38** / **50**.
- `torch.nonzero`: toy **36** → **37** → production **38**.
- referenced: `DataLoader` reminder + link cell **15**; `F.cross_entropy` reminder + links cells **0**, **15**, **33** — all targets resolve.

---

## Module / interface / test / originality evidence

- **Promoted module** (`src/from_scratch_lib/book1/instruction.py`, 409 lines): `InstructionDataset(data, tokenizer)` with `__getitem__ -> tuple[list[int], list[int]]` (`full_ids = prompt + response + <|endoftext|>`) and `custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=1024, device="cpu")` — signature, defaults, dynamic padding, prompt/pad masking order, truncation, and device move all match `INTERFACES.md` §`book1/instruction.py`. Validation raises `ValueError` naming the offending values, as the contract requires. The module never imports the notebook.
- **Tests** (`tests/book1/test_instruction.py`, 61 cases): import `from_scratch_lib.book1.instruction` (line 23), never the notebook; cover formatting, empty-context omission, EOT invariant, determinism, copies-not-aliases, padding width, shift-by-one, kept-first-EOT, prompt masking, truncation, custom pad/ignore ids, device moves, validation errors, masked-loss equivalence, gradient flow, one-step loss decrease, and `DataLoader` integration. `ruff`: `All checks passed!`; `pytest`: **61 passed in 3.87 s**.
- **Wrap-up equality**: cell **66** compares item lists, input tensors, and target tensors with `torch.equal`, then asserts — all `True`, and `library agrees with the inline implementation` printed.
- **Originality**: spot-checked `b1` printed pp.206–212 (`format_input`, empty-input behaviour, 85/10/5 split, three-stage figure, 1,100 entries / 204 KB), pp.222–228 (`ignore_index` demo with the book's own `tensor(1.1269)`, keep one 50256, optional instruction masking and the Shi et al. reference, `partial` + `allowed_max_length=1024`, varying batch widths `8×61`, `8×76`, GPT-2 medium 355M, `generated_text[len(input_text):]`), pp.231–235 (2-epoch `5e-5` run, extraction, 52,002-entry Alpaca exercise). All explanatory prose is freshly written; shared strings are the canonical Alpaca template/headers and reference code patterns the lesson teaches. The notebook's characterisation of the book's extraction (cell 57) is accurate: the book does slice `generated_text[len(input_text):]`.
- **Page mapping**: PDF 226 = printed 204; PDF 271 = printed 249 — header `Printed pages: 204–249 · PDF pages: 226–271` correct.

---

## ADVISORY (prose-level, **not** part of the verdict; none contradicts executed stdout)

1. **A1 — cell 47:** "about one seven-thousandth of GPT-2 small". GPT-2 small is 124M parameters, so `37,120` ≈ **1/3,340** (one *three*-thousandth). The executed `parameters: 37120` is correct; only the ratio label is loose. Suggest "about one three-thousandth".
2. **A2 — cell 02:** "the book takes `234` updates over `935` entries in its 2 epochs". With the book's own `batch_size=8` + `drop_last=True` (p.247), `935 // 8 = 116` batches/epoch → **232**; 234 assumes a kept tail. Book-side arithmetic only, not notebook output.
3. **A3 — cell 19:** "padding with `0` would be padding with the letter table's first BPE piece". GPT-2 id `0` is `"!"` (punctuation), not a letter. The behavioural point (id 0 is a real token, so the loss would grade every pad column) is correct.
4. **A4 — cell 68:** names the next notebook (7.8 LoRA) but does not hyperlink it, while `STYLE_GUIDE.md` §final cell asks for a relative link to the next notebook. All **18** local links that do exist resolve (including `../src/from_scratch_lib/book1/instruction.py` and `../tests/book1/test_instruction.py`).
5. **A5 — cell 05:** "one JSON object per line, `24` lines long in the source". The fixture is a JSON *array* whose 24 object lines each fit on one line; the entry count 24 is correct. Suggest "24 object lines inside one JSON array".
6. **A6 — cells 01 / 18 / 46:** `get_gpt2_encoding`, `download_and_load_gpt2`, and `load_weights_into_gpt` are imported inside the `else:` branches rather than the setup cell. This keeps the offline fast path import-free and is defensible; noted only for consistency with `STYLE_GUIDE.md` cell-1 import guidance.
7. **A7 — cell 15:** the "pad to dataset vs pad to batch" ASCII diagram uses illustrative row lengths (`37`, `54`, `41`, `50`); `41` is not an actual sequence in the fixture, so the panel is a schematic rather than a measured table. The measured widths appear later in cell 29 and are correct. Could add "illustrative" to the caption.

## Why PASS

Rubric 5 was the only failing item at attempt 1, and both contradicting statements have been corrected to match the executed stdout byte-for-byte (re-measured here on a fresh CPU run and on an independent replay of all 29 code cells). Everything else is met on measured evidence: execution 13.5 s with zero tracebacks, all four lessons at full depth with the required anatomy, all five owned gap APIs micro-taught before production use, every behavioural gotcha reproducing, all four unexecuted solutions matching, the promoted module/interface/test triple green, and a clean ownership record. The remaining observations are prose polish (A1–A7), none of which asserts a behaviour or number that contradicts stdout.

## Transition

`in_review → ready_to_integrate` with this report. Verified command: `nb_tool.py execute --device cpu --timeout 60` (13.5 s / 14.93 s wall) + `validate --require-executed` (PASS) + `stats --json` + `read-outputs` + full 10-point rubric + replay of all 29 code cells + re-run of all 23 gotchas and 19 quoted-number groups + `ruff`/`pytest` (61 passed). No notebook prose/code, `src/`, `tests/`, or governance edits were made by QA; only outputs were refreshed. Optional prose polish (A1–A7) can be folded into a future pass without reopening this task.

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m07_07_instruction_tuning` | **PASS** | Markdown cells [0, 15, 68] only (3 of 69) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | None blocking |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_07_instruction_tuning.ipynb --require-executed` → PASS.
- Rewrites (5 links): `06_data_loaders.ipynb` → `../01_learning/m01_02_mlp_multiclass.ipynb` (§1.8, three links); `01_what_is_pytorch.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb` (§1.0, helper `get_artifacts_dir`); labels `1.8 Training an MLP on handwritten digits`, `DataLoader`, `get_artifacts_dir`.
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `DataLoader` (owner `m01_02_mlp_multiclass`) reminder + link at cells 0 and 15; `F.cross_entropy` (owner `m07_03_pretraining`) link preserved.
- Preservation: All pre-existing non-M0 links preserved (including `m07_01`, `m07_03`, `m07_04`, `m07_06`, `m06_04`, `instruction.py`, `test_instruction.py`).
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
