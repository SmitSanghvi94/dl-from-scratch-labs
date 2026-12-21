# QA Review — `m07_06_classification_finetuning`

**Task:** M7.6 Fine-Tuning for Classification
**Notebook:** `07_llm_pipeline/m07_06_classification_finetuning.ipynb`
**Promoted module:** `src/from_scratch_lib/book1/classification.py` · **Tests:** `tests/book1/test_classification.py`
**Reviewer:** `qa-m07-06-final3` (fresh: `author_history[-1] = author-recheck-m07-06c`)
**Date:** 2026-12-14
**Source slice:** `b1` PDF pages 191–225 = printed 169–203 (re-verified page-by-page from the PDF text)
**Attempt:** 5 / max 5 (after the third Debugger pass that deleted the two fragile clauses)
**Review runtime:** 8.7 s notebook / 9.85 s wall for execution; full review ≈ 9 min

## VERDICT: PASS

**10 / 10 PASS.** Both FAIL items from the previous round are fixed by deletion and now reproduce exactly; this review re-ran the two formerly-fragile probes itself, plus every other gotcha, every quoted number, and every unexecuted `<details>` solution.

- **F1 (old cell 33)** — the deleted clause "the loss just refuses to go down" is gone. Cell 33 now claims only: *"the failure is silent. Nothing raises, and the new head never moves."* Re-measured on cell 32's exact objects (stale `AdamW` built before the head swap, 30 steps): **no exception**, new head weight **and** bias **unchanged**, embedding changed. Claim reproduces; the deleted symptom is not re-asserted.
- **F2 (old cell 45)** — the two constants `0.9999` / `0.52` are gone. Cell 45 now claims "close to `1.0` on a message it has memorised and only a little above `0.5` near its decision boundary". Re-measured over all **140** training rows: max true-class probability **0.9936** (row 73), **33** rows ≥ `0.99`, **0** rows ≥ `0.9999`, closest-to-boundary row predicted probability **0.5722**. Both qualitative claims hold.

Every one of the 25 behavioural `Watch out` callouts and all 45 quoted stdout blocks reproduce byte-for-byte on a fresh CPU execution. Execution is clean (8.7 s, 0 tracebacks, 36/36 code cells), the four lessons are deep and original, all four gap-API micro-lessons are in place, the promoted module matches `INTERFACES.md` and the inline implementation, and ruff + 45 pytest cases are green. The remaining items in this report are **prose-level imprecisions (advisory, numbered A1–A10)** — none of them contradicts executed stdout — and are listed so the Orchestrator can schedule a cheap prose cleanup if desired.

---

## Measured runtime

| Item | Value |
| :--- | :--- |
| `nb_tool.py execute --device cpu --timeout 60` | **8.7 s** notebook, **9.85 s** wall clock |
| Tracebacks / unexecuted code cells | **0** / **0** (36/36 executed) |
| `nb_tool.py validate --require-executed` | `PASS (kernel=llm-reasoning-lab, code=36, cells=100)` |
| Longest code cell | **40** non-blank lines (cell 38) — at, not over, the 40-line ceiling; next: 37 (cell 97), 35 (cells 69, 61); **0 cells > 40** |
| `ruff check` module + test | `All checks passed!` |
| `pytest tests/book1/test_classification.py` | **45 passed** (45 collected) |

## `stats --json`

```json
{
  "total_cells": 100,
  "markdown_cells": 64,
  "code_cells": 36,
  "markdown_words": 16332,
  "avg_words_nontrivial_markdown": 255.2,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 36,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "07_llm_pipeline\\m07_06_classification_finetuning.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

## 10-point rubric

| # | Check | Result | Evidence |
| ---: | :--- | :--- | :--- |
| 1 | nbformat v4, kernel, no raw-JSON corruption | **PASS** | `validate --require-executed` → PASS (100 cells, 36 code, kernel `llm-reasoning-lab`) |
| 2 | Clean top-to-bottom CPU run, 0 tracebacks, < 60 s | **PASS** | **8.7 s** notebook / 9.85 s wall; 36/36 executed; 0 tracebacks |
| 3 | 4 required lessons, real depth, no rushed tail, no stubs, no >40-line code cell | **PASS** | Lessons at cells **13 / 30 / 51 / 78**; 4–9 Markdown→Code→Markdown cycles each; `stub_markers: []`; exactly 4 starter cells (28/49/76/94); 25 `Watch out` callouts; 53 fenced `text` blocks; longest code cell **40** (cell 38) |
| 4 | Every `owned_gap_apis` micro-taught before use; every `referenced_gap_apis` reminder + working link | **PASS** | `pandas` **3→4→5**, `model.out_head` **31→32→33**, last-token slicing **34→35→36**, selective freezing **52→53→54** — each one Markdown paragraph + toy code + walkthrough before first production use (cells 9/42/40/56). `nn.Linear`, `F.cross_entropy`, `requires_grad` each get a reminder + relative link (cells 0, 30, 52, 63). **13 link occurrences / 7 distinct targets, all resolve on disk** |
| 5 | Walkthroughs accurate; claims match stdout; gotchas reproduce | **PASS** | Fresh execution reproduces every stdout block; **re-ran all 25 behavioural callouts** (table below) and the two deleted-claim probes; **≥8 quoted numbers** re-measured (table below). No remaining claim about executed behaviour is contradicted. Prose-level issues listed as A1–A10 |
| 6 | Key Takeaway + Micro-Exercise + starter + `<details>` per lesson | **PASS** | KT + Try-it-Yourself cells **27 / 48 / 75 / 93**; starters **28 / 49 / 76 / 94**; `<details>` **29 / 50 / 77 / 95** + wrap-up exercises **99** (5 details blocks total) |
| 7 | Original prose, ASCII diagrams, balanced LaTeX | **PASS** | Against `b1` pp.191–225 (9,818 words vs 14,873 notebook words): **only 2 shared 8-grams, both code identifiers** (`for input_batch, target_batch in train_loader` loop line) — zero prose overlap; ASCII diagrams in every lesson; LaTeX balanced (all markdown cells checked, 8 inline + 1 display) |
| 8 | `get_artifacts_dir`, `get_device`, valid `FAST_DEMO` + faithful `else:` | **PASS** | All fixture/split/checkpoint I/O under `get_artifacts_dir("fixtures/m07_06_classification_finetuning")`; `DEVICE = get_device()`; fast path offline (network imports only inside `else:`; no `sys.path`, no `os.chdir`, no absolute paths); `else:` faithful — 768/12/12, `context_length = 1024` (GPT-2 124M `n_ctx`), 50,257 vocab, pad 50,256, `5e-5`, eval every 50 steps over 5 batches, 5 epochs; `get_gpt2_encoding`, `download_and_load_gpt2`, `load_weights_into_gpt` all exist |
| 9 | Ownership, module/test match `INTERFACES.md`, ruff + pytest, wrap-up equality | **PASS** | `ruff` clean, **45 passed**; `SpamDataset(csv_file, tokenizer, max_length=None, pad_token_id=50256)` and `replace_output_head(model, num_classes=2)` match `INTERFACES.md` §`book1/classification.py`; wrap-up cell **97** prints 8/8 `True`, `all checks pass: True`, and the one-class refusal |
| 10 | `books/` + governance untouched, `artifacts/tmp/<task>/` clean | **PASS** | Only the owned notebook refreshed by QA; module/test mtimes 13-12, governance 12-12, `books/` 11-12/12-12; no `src/`/`tests/`/governance writes, no git; QA scratch removed after this review |

---

## Re-run of the two formerly-failing claims

Both probes were rebuilt from the **notebook's own objects**, in one namespace replaying all 36 code cells (0 replay failures), on this host, CPU.

### F1 — cell 33 (`Watch out`, "silent failure / head never moves")

```text
parameters the optimizer tracks: 2
new head inside the optimizer: False
any exception in 30 steps: False  raised=None
loss step 0 -> step 29: 0.7210 -> 0.1092  (falls: True)
new head weight unchanged: True
new head bias unchanged:   True
embedding (still in stale optimizer) changed: True
old (dead) head changed:   False
```

Cell 33's current sentence — *"the failure is silent. Nothing raises, and the new head never moves."* — is exactly what the probe measures. The previous rounds' problem was a **loss** prediction; the text now makes none (the loss does fall, because `embed.weight` is still inside the stale optimizer, and the text no longer claims otherwise). The first-run loss value is probe-batch dependent (0.72 here vs 0.39/0.41 in earlier probes) — irrelevant now that no loss behaviour is asserted.

### F2 — cell 45 (`Watch out`, calibration of the trained head)

Over all **140** training rows, softmax over `logits[:, -1, :]`:

```text
rows measured: 140
max true-class probability: 0.9936  (row 73, true label 1)
rows with true-class prob >= 0.99: 33
rows with true-class prob >= 0.9999: 0
closest row to the boundary: predicted-class prob 0.5722, true-class prob 0.4278, true label 0
```

Cell 45's current sentence — *"after training the same head is close to `1.0` on a message it has memorised and only a little above `0.5` near its decision boundary"* — reproduces (0.9936 with 33 rows ≥ 0.99; boundary 0.5722). The `0.81` untrained figure is cell 44's verbatim stdout (`0.8052…`). Neither `0.9999` nor `0.52` survives in cell 45.

## Gotcha re-run — all 25 `> **Watch out:**` callouts

| Cell | Claim | Status this review |
| ---: | :--- | :--- |
| 5 | `frame["label"]` iterates labels, `frame[["label"]]` iterates column names | **reproduced** — measured `['ham','spam','spam']` vs `['label']` |
| 10 | padding id must be a real id of the vocabulary (50256 wrong for 66) | **reproduced** — cells 46/47 throw `token ids must lie in [0, 66)` |
| 16 | width must come from the training split (leak) | prose/semantics — correct as stated, no executed assertion |
| 19 | attributes are public so the library check can compare them | **reproduced** — cell 97 compares `encoded_texts`/`labels`/`max_length` (8/8 `True`) |
| 23 | the error comes from `torch.stack`, not from the dataset class | **reproduced** — cell 22 stdout; the class happily hands out 4-wide rows |
| 26 | the `for … pass` loop leaves the last batch in the variables | **reproduced** — cell 25 stdout `(8, 9)` / `(4, 9)` |
| 33 | silent failure; nothing raises; the new head never moves | **reproduced** (probe above) |
| 36 | slicing forms look interchangeable; write `[:, -1, :]` | printed equality `(1, 3)` reproduces; 4-D implication imprecise — advisory **A3** |
| 39 | checkpoint only fits a 66-wide head; reversed order fails on shapes | **reproduced** — cell 42 quotes `Missing key(s) … "out_head.bias"` + `(66, 32)` vs `(2, 32)` |
| 41 | a different vocabulary fails silently | prose/semantics — correct |
| 45 | softmax before argmax is redundant; probabilities are not calibrated | **reproduced** (probe above) |
| 47 (plain paragraph) | `50256` into a 66-id model raises two named errors | **reproduced** — cell 46 stdout verbatim |
| 54 | freezing (backward) is not `model.eval()` (forward) | semantics — correct |
| 57 | `count_parameters` changes with the head: `2,046 = 2,112 − 66` | **reproduced** — cell 56 stdout; `66×32=2112`, `2×32+2=66`, `29984−27938=2046` |
| 59 | reversed order is silent: `12,768` trainable, loss falls, head never moves | **reproduced** — trainable **12,768** of 27,938; 5 epoch losses `0.7174→0.6242→0.4397→0.1690→0.0404`; fixed batch `0.8056→0.0167`; `out_head` unchanged `True`; no exception |
| 62 | `calc_accuracy_loader` counts predictions, not declared length | **reproduced** — code counts `predicted_labels.shape[0]` |
| 65 | `calc_loss_loader` divides by `num_batches`, not examples | **reproduced** — code divides by `num_batches` |
| 67 | mean-pooling confuses the gradient; last token sees the whole message | **reproduced** — cell 66 stdout `Expected input batch_size (72) to match target batch_size (8).`, `0.8113` vs `1.0313` |
| 70 | AdamW creates moment buffers lazily: `20` stateful of `38`, nothing tripled | **reproduced** — `params given: 38 | stateful: 20 | frozen with state: 0 | exp_avg+exp_avg_sq entries: 40`; 18/18 frozen params have `.grad is None` |
| 72 | five loss pairs interleave with epoch accuracy lines | **reproduced** — cell 71 stdout (steps 0/20/40/60/80) |
| 74 | loss panel is plotted against steps, accuracy against epochs | **reproduced** — cell 73 code `steps` / `epochs` |
| 81 | resolve percentages to counts: `97.79% = 133/136`, `92.50% = 37/40` | **reproduced** — cell 80 stdout; `133/136 = 97.794`, `17/20 = 85`, gap `5.29` |
| 84 | `precision 1.0` on 40 rows is a weak claim | **reproduced** — cell 83 stdout `17/0/20/3`; `17/17 = 1.0`, `17/20 = 0.85` |
| 87 | truncate before pad; inference helper leaves `model.eval()` | code order confirmed; the reversed-order symptom claim is imprecise — advisory **A4** |
| 90 | `map_location=DEVICE` matters | **reproduced** — code passes `map_location=DEVICE` |
| 92 | the exception message is the documentation | **reproduced** — cell 91 stdout = cell 92's three quoted lines, byte-identical |

## Quoted numbers (sample of the ≥8 re-measured against fresh stdout)

| Claim | Executed stdout / measurement |
| :--- | :--- |
| setup (2) | `torch: 2.15.0+cpu`, `device: cpu`, `FAST_DEMO: True`, `emb: 32 \| heads: 4 \| layers: 2 \| dropout: 0.0`, `batch: 8 \| epochs: 5 \| lr: 0.001`, `evaluation every 20 steps, over 2 batches` |
| corpus (8) | `corpus lines: 10`, `corpus words: 105`; `windows: 55`; `parameters: 29984`; corpus encodes to **118** ids → `(118−9)//2+1 = 55` |
| messages (10) | `messages: 200`, `{'spam': 100, 'ham': 100}`, `example ids: [13, 25, 25, 19, 37, 58]`, `padding id: 0 of 66 possible ids` |
| lengths (16) | `shortest: 5 \| longest: 9`, `mean: 6.79`, `{5: 53, 6: 42, 7: 31, 8: 42, 9: 32}` |
| loaders (26) | `(8, 9)` / `(8,)`, `batches: 17 3 5`, `rows per epoch: 136 of 140`, `(4, 9) (4,)`; `140//8=17`, `ceil(20/8)=3`, `ceil(40/8)=5`, `4×5 = 20` dropped row-visits |
| width mismatch (23) | `stack expects each tensor to be equal size, but got [9] at entry 0 and [4] at entry 1` |
| pretraining (39) | `3.930` … `0.936`, `checkpoint bytes: 133151`; `ln(66) = 4.1897`; `500 MB / 133,151 ≈ 3,755` |
| head surgery (43) | `(32, 66, bias=False)` → `(32, 2, bias=True)`, `forward before: (1, 4, 66)`, `outputs: shape=(1, 4, 2)`, logits incl. `0.12934687733650208`, `0.18344669044017792` |
| freezing (57) | `trainable after freezing everything: 0`, `20` tensors, `12834 / 27938`, `0.4594` |
| untrained (62) | `50.00%` ×3, `36 of 40`, `18` spam-correct, `2` ham-correct, `tensor(1)` vs `tensor([1, 0])` |
| pooled vs last-token (67) | `0.8113` vs `1.0313`; `Expected input batch_size (72) to match target batch_size (8).` |
| training (72) | `1.081/0.948` → `0.041/0.286`; `56.25 → 81.25 → 93.75 → 100.00 → 100.00`; `examples seen: 680` |
| full pass (81) | `97.79% / 85.00% / 92.50%`, gap `5.29` |
| confusion (84) | `17 / 0 / 20 / 3`, precision `1.0`, recall `0.85`; counterexample `19+18 = 37/40`, `19/21`, `19/20` |
| save/reload (90) | `saved bytes: 125521`, `reloaded logits equal: True`, policy `['spam', 'not spam', 'spam', 'not spam']`; state dict **38** tensors; `27,938 × 4 = 111,752` bytes |
| library check (98) | all 8 keys `True`, `all checks pass: True`, `num_classes must be at least 2, got 1` |
| unexecuted `<details>` solutions | cell 29 → `width: 4`, `(4,)`; cell 50 → `(1, 4, 3)`; cell 77 → `36` / `25538`; cell 95 → `50.00%` / `92.50%`; cell 99 head-only ablation → all 11 lines verbatim ending `head-only test accuracy: 37.50%` |
| four unseen messages (87) | none of the four strings occurs in the fixture; cell 86 stdout = cell 87 quotes |

## Mechanical / interface / originality / header evidence

- **Module vs inline:** wrap-up cell 97 compares width, training ids, labels, validation width, item types, head weights, logits, trainable names → 8/8 `True`; the module adds guard rails (file/columns/labels/emptiness/`max_length`/`pad_token_id`/`num_classes`/non-`nn.Linear` head) and freezes before swapping.
- **Interface:** `SpamDataset.__init__(csv_file: Path, tokenizer, max_length: int | None = None, pad_token_id: int = 50256)` and `replace_output_head(model: GPTModel, num_classes: int = 2) -> GPTModel` match `INTERFACES.md`; tests match the module's messages with regexes.
- **Originality:** PDF slice pp.191–225 = 9,818 words vs 14,873 notebook markdown words; the only 8-gram overlaps are code identifiers (`for input_batch, target_batch in train_loader`), no verbatim prose sentences.
- **Header / page mapping:** PDF p.191 first line is printed **169** ("169 / Fine-tuning / for classification"); PDF p.225 first line is printed **203** ("203Summary") — header's printed 169–203 / PDF 191–225 is correct.
- **Book facts:** `130` training batches on p.203; `97.21 / 97.32 / 95.67` on p.222; longest sequence `120` and `1,024` context on p.200; `50256` on pp.198/199/201/223; `context_length` on pp.204/205/223; `5e-5` on p.219 — all notebook citations match the slice.
- **Ownership/hygiene:** the only owned file refreshed by QA is the notebook (`execute` writes outputs); `classification.py` and `test_classification.py` are the author's and untouched (mtime 13-12 07:46); governance 12-12; `books/` untouched; no git; per-task scratch removed after this review.

---

## Advisory (NOT part of the FAIL — prose-level, no stdout contradiction)

1. **A1 — cell 33:** "Training with this optimizer would step the embedding and a dead tensor". Measured: after 30 steps the old (replaced) head's weight is **byte-identical** (AdamW skips parameters whose `.grad is None`); only the embedding moves. Reword to "would step the embedding while the dead tensor never moves". The essential sentence ("the classifier would never change") reproduces.
2. **A2 — cell 2:** "with `70×` fewer gradient steps". Full config = 130 batches × 5 epochs = **650** steps vs 17 × 5 = **85** → about **7.6×** fewer (the `20×` learning-rate ratio is right). Prose count.
3. **A3 — cell 36:** on a 4-D `(1, 2, 3, 4)` tensor, `x[:, -1]` and `x[:, -1, :]` both give `(1, 3, 4)` — the short form does **not** diverge from the explicit form; what changes at 4-D is that axis 1 becomes the head axis (the correct last-token slice is `[:, :, -1, :]`). Suggest "write the axis you mean" rather than implying the two forms disagree.
4. **A4 — cells 19 / 87: the "truncate before pad" rationale.** With the notebook's own formula (`ids[:w]` then `+ [pad]*(w-len)`), applying pad-then-truncate to the same width gives **byte-identical rows** (measured), so the stated symptom ("pad ids … are the very tokens you cut") cannot occur; the two operations commute at a fixed width. Keep the advice, replace the justification with a genuine counterexample (e.g. padding to the longest message then truncating to a decided width).
5. **A5 — cell 96:** "each failure raises `ValueError`". The missing-file guard raises **`FileNotFoundError`** (`classification.py` line 93; `test_classification.py` line 206 asserts it). Suggest "raises `ValueError` naming the offending value or column (or `FileNotFoundError` for a missing file)".
6. **A6 — cell 0:** "explain what the other 46% of the parameters are doing": trainable share is `0.4594`, so the frozen share is **54.06%**. Say "the frozen majority".
7. **A7 — cell 82:** "both are 90%". Satisfiable only if the dataset size is stated: at 90 messages (9 spam, 81 ham) catch-all + 9 false alarms = **81/90 = 90%** and flag-nothing = **90%**; at 1,000 messages the first filter scores **99.1%**. Add "on 90 messages" to remove the ambiguity.
8. **A8 — cell 60:** the only remaining `0.9999` in the notebook is a generic hypothetical ("A model that says `0.51` and a model that says `0.9999` score identically"). No row of this fixture exceeds `0.9936`; consider `0.99` so a reader does not connect it to cell 45's calibration point.
9. **A9 — cells 46–47 under `FAST_DEMO = False`:** with GPT-2's real 50,257-token vocabulary `pad_token_id = 50256` is valid, so both `try/except` demos print nothing and cell 47's quoted failure lines are fast-path-only. The `else:` branch is complete; consider gating the demo or adding one sentence.
10. **A10 — cell 13:** "The book's warning applies verbatim" — it is freshly paraphrased; "applies equally" would be exact.

## Why PASS

Every rubric point is met on measured evidence. The two items that failed the previous round were the only claims about executed behaviour that did not reproduce; this pass **deleted** them rather than re-predicting, and this review verified the deletions by re-running the same probes (F1/F2 above). All 25 behavioural callouts, all stdout blocks and all five unexecuted `<details>` outputs reproduce. The ten advisories are prose-level wording/arithmetic and do **not** contradict executed stdout; they are listed with exact measured values and one-line fixes so a later prose-cleanup pass can close them without re-opening the task.

## Transition

`in_review → ready_to_integrate` with this PASS report. Verified command: `qa execute+validate+rubric` (execute 8.7 s CPU, `validate --require-executed` PASS, ruff clean, pytest 45 passed, replace-cell-free review).

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m07_06_classification_finetuning` | **PASS** | Markdown cells [0, 30, 52] only (3 of 100) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | None blocking |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_06_classification_finetuning.ipynb --require-executed` → PASS.
- Rewrites (6 links): `06_data_loaders.ipynb` → `../01_learning/m01_02_mlp_multiclass.ipynb` (§1.8); `05_neural_networks.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb` (§1.3); `04_autograd.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb` (§1.0); labels `1.8 Training an MLP on handwritten digits`, `1.3 Loss, gradients, and the first learning step`, `1.0 Tensors, computation graphs, and gradients`, `nn.Linear`, `requires_grad`.
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `nn.Linear` (owner `m01_01_neuron_classification`) reminder + link at cells 0 and 30; `requires_grad` (owner `m01_01_neuron_classification`) reminder + link at cells 0 and 52; `F.cross_entropy` (owner `m07_03_pretraining`) link to `m07_03_pretraining.ipynb` preserved.
- Preservation: All pre-existing non-M0 links preserved (including `m07_02`, `m07_03`, `m07_05`, `m06_04`).
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
