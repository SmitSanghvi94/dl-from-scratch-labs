# QA Review — `m03_02_cnn_classification` (M3.2 Training a CNN on Real Images)

| Field | Value |
| :--- | :--- |
| Task ID | `m03_02_cnn_classification` |
| Notebook | `03_vision/m03_02_cnn_classification.ipynb` |
| Author | `author-wf13-m03_02_cnn_classification` (attempt 2 of 2) |
| QA agent | `qa-wf13-m03_02_cnn_classification` (fresh: `author_history[-1] != qa_agent`) |
| Source slice | `dl`, PDF pages 140–174 (printed 110–144) |
| Promoted module / test | none (`promoted_module: null`, `test_file: null`) |
| Rubric-5 scope | Behavioural/output claims and gotcha claims must reproduce against stdout (blocking). Prose-only page citations, character/line counts and provenance wording are advisory (see note below the table). |
| QA date | 2026-12-12 |

## Mechanical checks (measured)

| Check | Command | Result |
| :--- | :--- | :--- |
| Execute | `uv run python scripts/nb_tool.py execute 03_vision/m03_02_cnn_classification.ipynb --device cpu --timeout 60` | **10.7 s** (nb_tool report) · **11.8 s** wall clock incl. process start · 0 tracebacks · all 33 code cells executed |
| Validate | `nb_tool.py validate … --require-executed` | `PASS 03_vision\m03_02_cnn_classification.ipynb (kernel=llm-reasoning-lab, code=33, cells=95)` |
| Stats | `nb_tool.py stats … --json` | snapshot below |
| Read outputs | `nb_tool.py read-outputs … --max-chars 2000` | 29 non-starter cells executed + 4 starter stubs (no output) |
| Ruff / pytest | n/a | `promoted_module: null`, `test_file: null` — correctly absent; no library check cell either |
| Re-execution harness | in-memory `nbclient` re-run + 10 appended verification cells | all 33 cells re-ran clean; every solution/expected-output block reproduced verbatim (9.3 s) |
| Independent probes | fresh subprocesses (torch-only seed; sklearn/torchmetrics conventions) | see evidence tables |
| Scratch | `artifacts/tmp/m03_02_cnn_classification/` | absent; `artifacts/tmp/` is empty (cleaned) |
| Fixture tree | `artifacts/fixtures/m03_02_*` | only `m03_02_blood_smears` (192 PNGs) + `m03_02_toy_pipeline` (4 PNGs); the old stray `m03_02_tune/` is gone |

### `stats --json` snapshot

```json
{
  "total_cells": 95,
  "markdown_cells": 62,
  "code_cells": 33,
  "markdown_words": 15534,
  "avg_words_nontrivial_markdown": 250.5,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 33,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "03_vision\\m03_02_cnn_classification.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

### Per-lesson depth (measured from the cell list)

| Lesson | Cells | Markdown | Code | Words | `<details>` | Watch-outs | ASCII `\`\`\`text` blocks |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `## 3.5 Preparing an image dataset` | 3–25 | 15 | 8 | 3154 | 1 | 7 | 9 |
| `## 3.6 Training a CNN classifier` | 26–54 | 18 | 11 | 4087 | 1 | 10 | 12 |
| `## 3.7 Data augmentation for vision` | 55–71 | 11 | 6 | 2360 | 1 | 5 | 7 |
| `## 3.8 Reading a confusion matrix and per-class metrics` | 72–94 | 16 | 7 | 3583 | 2 | 6 | 10 |

Headings match `required_lessons` verbatim (`## 3.5`…`## 3.8`). Longest code cell: 34 lines (cells 1 and 11), all others ≤31 — under the 40-line ceiling. No rushed tail: lesson 3.8 has 7 code cells, 3583 words, 6 gotchas.

## 10-point rubric

| # | Check | Verdict | Evidence |
| ---: | :--- | :---: | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate` PASS (95 cells, 33 code, kernel metadata correct); JSON parsed cleanly for cell scan |
| 2 | Clean top-to-bottom CPU execution, 0 tracebacks, < 60 s | **PASS** | 10.7 s nb_tool / 11.8 s wall; `tracebacks: 0`; all 33 cells executed; no cell near the 60 s cap |
| 3 | All `required_lessons` present, full depth, no stubs, no >40-line wall | **PASS** | Four headings verbatim (cells 3/26/55/72); 15,534 words; per-lesson table above (≥6 code cells and ≥2360 words each); `stub_markers: []`; longest cell 34 lines |
| 4 | `owned_gap_apis` toy micro-lessons before production; `referenced_gap_apis` reminder + working link | **PASS** | `torchvision.transforms`: md 4 → toy 5 → walkthrough 6 (before first use in 14); image dataset pipeline: md 7 → toy `ImageFolder` 8 → walkthrough 9; `nn.AdaptiveAvgPool2d`: md 27 → toy `(1,2,4,6)` 28 → walkthrough 29 (before model use in 34). Reminders: `nn.Conv2d` (cells 0, 26), `DataLoader` (cells 0, 3), data augmentation (cell 55). 9 of 10 links resolve; only the forward link to the not-yet-authored `m03_03` is missing (advisory A1) |
| 5 | Walkthrough numbers match stdout; every gotcha reproduces | **PASS** | 34-row number cross-check table below, all ✅; all 28 Watch-out callouts (cells 6, 9, 12, 15, 17, 20, 22, 29, 32, 35, 38, 41, 43, 45, 47, 49, 51, 58, 61, 64, 66, 68, 75, 78, 81, 84, 87, 90) replayed, every behavioural claim reproduced (gotcha table below). Prior failures F1–F6 are all fixed and re-verified |
| 6 | Key Takeaway + Micro-Exercise + starter + `<details>` solution per lesson | **PASS** | Lessons close at 23/24/25, 52/53/54, 69/70/71, 91/92/93; `details_blocks: 5` (4 lesson solutions + wrap-up book exercises); `starter_code_cells: 4`; every starter cell is comment-only and followed by a solution with exact expected output |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | 12-gram overlap with PDF 140–174: **0**; 10-gram: 1 (the API call `torch.utils.data.random_split(dataset, [0.8, 0.2])`, not prose); 8-gram: 4 (API calls only). Diagrams at cells 3 (folder→tensor flow), 26 (shape ledger), 55 (augmentation flow), 72 (confusion-matrix box) = 1 per lesson. No `$` in any markdown cell, so nothing to unbalance. No duplicate markdown/code blocks (hash scan). No hype filler |
| 8 | Artifact I/O via `get_artifacts_dir()`, device via `get_device()`, `FAST_DEMO` path valid | **PASS** | All fixture I/O under `get_artifacts_dir()/fixtures/…` (cells 8, 11); no absolute paths, no `sys.path`, no `os.chdir`, no `.cuda()`, no network/download call anywhere (regex scan: the only "download" hits are the words in cells 1/2/10 explaining that no download happens); `set_seed(123)` + `get_device()` printed in cell 1. `FAST_DEMO` occurs **only** in cell 1 and its `else:` branch is now described honestly (size-only rescale of the same synthetic generator, 2×13,779 = 27,558 PNGs) — the false "real dataset download" story from attempt 1 is gone. `requires_fast_demo` is `false` for this task |
| 9 | Strict file ownership; promoted module/test match `INTERFACES.md` | **PASS** | No `promoted_module`/`test_file`, so no module-vs-inline check is required (correctly absent). Ownership mtime scan of `03_vision/`, `src/`, `tests/`, `scripts/`, governance files over the author window 18:14:34Z–18:24:50Z (=23:44:34–23:54:50 IST): no worker file touched; the only other in-window writes are other tasks' review files. `INTERFACES.md` unchanged and correctly not needed |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11 19:12 / 2026-12-12 13:13, all before the author window; `pyproject.toml`/`uv.lock`/`CURRICULUM.md`/`INTERFACES.md` untouched in the window (`STYLE_GUIDE.md` 23:43:50 and `PROGRESS.md` 23:37:40 precede the 23:44:34 claim); `artifacts/tmp/` empty; stray `m03_02_tune/` fixture removed |

**Rubric score: 10 / 10 → VERDICT: PASS**

## Cell-indexed evidence — quoted claims vs measured values

Numbers were re-derived by re-executing the notebook and by independent probes (`V1`–`V10` verification cells, fresh subprocesses). "matched" = byte-identical to the quoted fenced output.

| Cell | Claim in Markdown | Measured | Match |
| ---: | :--- | :--- | :---: |
| 2 (from 1) | `torch: 2.15.0+cpu`, `torchvision: 0.29.2+cpu`, `device: cpu`, `28`, `96`, `16`, `32`, `8`; "Five printed lines pin eight facts" | stdout is exactly 5 lines; the paragraph enumerates torch, torchvision, device, image size, images/class, batch, eval batch, epochs = 8 | ✅ |
| 2 | `else:` branch = `13,779` per class, `32`/`256` batches, `5` epochs; "`FAST_DEMO = False` would write `27,558` synthetic PNGs instead of `192`" | code branch matches; 2 × 13,779 = **27,558**; `FAST_DEMO` only in cell 1; no download call in any cell | ✅ |
| 5/6 | `raw PIL image: L (6, 4)`; `compose steps: 2`; `(1, 8, 8)` float32; `raw pixel max: 230` → `tensor max: 0.902`; `TypeError: Invalid shape (1, 8, 8) for image data` | stdout identical; 230/255 = **0.90196** → 0.902; `arange(24)*10` max = 230 | ✅ |
| 8/9 | `classes ['Alpha','Beta']`, `class_to_idx {'Alpha':0,'Beta':1}`, `len: 4`, `Image (16, 10)`, `.\Alpha\0.png`, `PNG on disk is L \| ImageFolder hands back RGB`, exact `RuntimeError … expected input[1, 3, 10, 16] … got 3 channels` | stdout identical; toy tensor is (3, 10, 16) so "10 rows, 16 columns" is right | ✅ |
| 11/12 | `fixture root: cell_images inside m03_02_blood_smears`; `PNG files: 192` = 2 × 96; `side lengths used: [48, 52, 56, 60]`; equal numbers per size | 192 files; PIL size histogram `{(48,48):48, (52,52):48, (56,56):48, (60,60):48}` = 24 per class per size | ✅ |
| 14/15 | `len(dataset): 192`; `(3, 28, 28)` float32; `label[0]: [1.0] shape (1,)`; `raw folder label of item 0: 0` | stdout identical; `dataset[0][0].shape == (3,28,28)`, label `[1.0]` | ✅ |
| 16/17 | `grid indices [0,1,2,3,96,97,98,99]`; `pixel range of item 0: 0.051 to 0.957`; "indices 0–95 one class then 96–191 the next" | identical stdout; `samples[0].cls=0`, `samples[95]=0`, `samples[96]=1`, `samples[191]=1` | ✅ |
| 19/20 | `154 / 38`, `10 / 2` batches; `9 infected / 7 uninfected`; `images in the last batch: 10`; "second validation batch holds only 6"; `ValueError: Target size (torch.Size([16])) …` | train sizes `[16×9, 10]`; val sizes `[32, 6]`; 154+38 = 192; labels sum 9; error text verbatim | ✅ |
| 21/22 | `PIL sizes without a transform: [(48,48),(52,52),(56,56),(60,60)]`; exact `RuntimeError: stack expects each tensor to be equal size … [3, 52, 52] at entry 1` | stdout identical | ✅ |
| 25 (solution) | `tensor shape: (3, 12, 12)`; `raw label of item 0: 0 \| which means: Alpha` | re-ran snippet verbatim: `(3, 12, 12)`, `Alpha` | ✅ |
| 28/29 | `(1,2,1,1)`, `(1,2,2,3)`; means `11.5`, `35.5`; "channel 0 holds 0…23, channel 1 holds 24…47"; `addmm: … (2x1 and 2x1)` | stdout identical; 11.5 = (0+23)/2, 35.5 = (24+47)/2 | ✅ |
| 30/31/32 | `first linear width: 2352` (3·28·28); `dense parameters: 75329` = 2352·32+32 + 32·1+1; pre-flattened `(2, 2352)` → `(2, 1)` **with no error**; 32×32 → 3072 | 75329 = 75296+33; stdout shows `(2,1)` and no exception; 3·32·32 = 3072 | ✅ (F1 fixed) |
| 34/35 | trace `(1,3,28,28)→(1,8,26,26)→(1,8,13,13)→(1,16,11,11)→(1,16,5,5)→(1,16,3,3)→(1,16,1,1)→(1,1)`; `cnn parameters: 3729` = 224+1168+2320+17; `top-level children ['base','connector','head']`; `base children ['0'…'7']`; "roughly twenty times fewer" | trace identical; 3729; 75329/3729 = **20.201**; children lists identical to stdout | ✅ (F2 fixed) |
| 37/38 | `one batch: loss 0.6807 \| accuracy 0.625`; 0.625 = 10/16; "just under ln 2 = 0.6931" | identical; 0.625×16 = 10; ln 2 = 0.693147 | ✅ |
| 40/41 | `untrained validation: loss 0.7077 \| accuracy 0.421`; `0.421 = 16/38`; "just above ln 2 = 0.6931" | identical; 16/38 = 0.4211 | ✅ |
| 42/43 | 8-epoch dense curve (0.9436 → 0.6936, val 0.6890 → 0.6917); "`0.6947`, only `0.0016` above `ln 2 = 0.6931`"; "80 gradient steps"; `16/38 = 0.421`, `22/38 = 0.579` | curve identical; 0.6947 − ln 2 = **0.001553** → 0.0016; 10 batches × 8 = 80; 22/38 = 0.5789 | ✅ (F3 fixed) |
| 44/45 | `0.495` ×8; "logit `log(0.495 / 0.505) ≈ -0.02`"; always-"uninfected" accuracy = 22/38 = 0.579 | identical; ln(0.495/0.505) = **−0.02000**; 22/38 = 0.5789 | ✅ |
| 46/47 | CNN curve 0.7041 → 0.0427 / val 1.000; "epoch 4 val acc 1.000 vs train 0.630"; "676 placements" (26·26); "0.429 → 0.994" | identical; 26·26 = 676 | ✅ |
| 48/49 | probs `[0.02, 0.018, 0.02, 0.994, 0.019, 0.02, 0.02, 0.975]`; "`−log(1 − 0.02) ≈ 0.0202`", "`−log(0.994) ≈ 0.006`"; gain `0.421`; val loss `0.0159` | identical; −ln(0.98) = 0.02020; −ln(0.994) = 0.00602; 1.000 − 0.579 = 0.421 | ✅ |
| 50/51 | `0.035460` then `0.070919`; "2 × 0.035460 up to the last digit"; with `zero_grad` both `0.035460` | identical; 2×0.035460 = 0.070920 (Δ 1e-6, explicitly acknowledged) | ✅ |
| 54 (solution) | `(1,16,4,4)`, `(1,16,1,1)`, `(1,1)`; `dense baseline on 32x32: addmm: mat1 and mat2 shapes cannot be multiplied (1x3072 and 2352x32)` | re-ran verbatim: identical incl. error text | ✅ |
| 57/58 | `clean copies equal: True`, `augmented copies equal: False`, `mean abs difference: 0.1665`, `first augmented copy (3,28,28)`, `steps … 5`; "a fresh process that seeds only `torch.manual_seed(123)` reproduces the same 0.1665" | identical stdout; fresh subprocess with **only** `torch.manual_seed(123)` → **0.1665**, `torch.equal == False` | ✅ |
| 60/61 | `same split as the clean run: True`; `index reused: 190` = Uninfected; diff `0.2611` > `0.1665`; `154 / 10` | identical; `samples[190][1] = 1` → `Uninfected`; 0.2611 > 0.1665 | ✅ |
| 63/64 | augmented curve; final train loss `0.0903` vs `0.0427`; wobble `0.968 → 0.916 → 0.968 → 0.994`; val 1.000 first at epoch 3; dips `0.974`, `0.947` | identical | ✅ |
| 65/66 | `change caused by augmentation: 0.0`; augmented loss `0.0287` vs clean `0.0159` "about twice" | identical; 0.0287/0.0159 = **1.805** | ✅ |
| 67/68 | clean `[(0.0287, 1.0), (0.0287, 1.0)]` identical `True`; augmented `[(0.0476, 1.0), (0.041, 1.0)]` identical `False` | identical | ✅ |
| 71 (solution) | `equal pairs among 3 draws: 0`; `mean abs difference vs first: [0.4031, 0.0003]` | re-ran verbatim: identical | ✅ |
| 74/75 | `tensor([[22, 0], [0, 16]])`; `(38,)` / `(38,)`; trace 22+16 = 38; `IndexError: tensors used as indices must be long, int, byte or bool tensors` | identical | ✅ |
| 77/78 | `TP=16 FN=0 FP=0 TN=22`; all metrics `1.0000`; formulas `(16+22)/38`, `16/(16+0)`, `22/(22+0)`, macro = mean | identical; formulas re-checked; empty-positive precision path returns 0.0 | ✅ |
| 80/81 | dense matrix `tensor([[22, 0], [16, 0]])`; `images the baseline calls infected: 0 of 38`; accuracy `0.5789` | identical; 22/38 = 0.5789; float-vs-int comparison runs without error | ✅ |
| 83/84 | `0.5789` vs `1.0000`; "gap 0.42"; recall `0.0000` vs `1.0000` | identical; 1 − 0.5789 = 0.4211 | ✅ |
| 86/87 | flagged `16, 16, 15, 14, 5`; recalls `1.0000, 1.0000, 0.9375, 0.8750, 0.3125`; "no clean image above 0.20"; "misses two thirds" at 0.99 | recomputed from `probabilities`/`targets`: `[(0.2,16,1,1),(0.5,16,1,1),(0.8,15,1,.9375),(0.95,14,1,.875),(0.99,5,1,.3125)]`; max clean prob **0.0198**; 11/16 missed = 68.75% | ✅ |
| 89/90 | `(6, 1)`; argmax `[0,0,0,0,0,0]`; distinct `[0]`; `0 of 6`; "the trained CNN would report 0.5789 through this line" | identical; `argmax(probabilities.view(-1,1))` accuracy = **0.5789**, distinct `[0]` | ✅ |
| 93 (solution) | `tensor([[22, 0], [1, 15]])`; `accuracy at threshold 0.8: 0.9737` = 37/38 | re-ran verbatim: identical; 37/38 = 0.9737 | ✅ |
| 94 (Exercise A) | `kernel shape (8,3,3,3)`, `216` values, `8` filters, `(3,3)` | re-ran verbatim: identical; 8×3×3×3 = 216 | ✅ |
| 94 (Exercise B) | `[(1, 8, 26, 26)]`, `new records after removal: 0` | re-ran verbatim: identical | ✅ |
| 94 (wrap-up) | `192` PNGs / 4 sizes / `Parasitized`=0 / `28×28` / `(3,28,28)` / `154`+`38` / `(16,3,28,28)`+`(16,1)` / dense `75329` @ loss `0.6936` acc `0.579` / CNN `3729` @ `0.0159` / `1.000` / grad `0.035460`→`0.070919` / augmentation `0.0` / recall `1.0000→0.9375→0.8750→0.3125` / argmax `[0,0,0,0,0,0]` | every value matches the executed outputs above | ✅ |

> **Rubric-5 scope note.** Per `STYLE_GUIDE.md` §10, prose-only page citations, character/line counts and provenance wording are advisory unless they contradict executed output. Two such items are listed as advisory (A2, A3); the behavioural claims and every gotcha were re-executed and all reproduce.

## Gotcha replay (rubric 5)

All 28 `> **Watch out:**` callouts (cells 6, 9, 12, 15, 17, 20, 22, 29, 32, 35, 38, 41, 43, 45, 47, 49, 51, 58, 61, 64, 66, 68, 75, 78, 81, 84, 87, 90) were read, and each one that asserts a result or exception was replayed.

| Cells | Claimed mechanism | Replay result |
| :--- | :--- | :---: |
| 6 | `plt.imshow` on `(1,8,8)` raises `TypeError`; fix is `permute(1,2,0)` (used in cell 16) | printed `TypeError` matches; cell 16 uses `permute(1,2,0)` | ✅ |
| 9 | `ImageFolder` converts grayscale to RGB, so a 1-channel conv raises `RuntimeError` | stdout shows both L→RGB and the exact error | ✅ |
| 12 | forgetting `Resize` fails at stack time | cells 21/22 show the real `RuntimeError` | ✅ |
| 20 | `(16,)` target vs `(16,1)` logits raises `ValueError`; the seeded first batch is reproducible | error text matches; re-seeded `next(iter(train_loader))` twice → identical | ✅ |
| 22 | `AdaptiveAvgPool2d` cannot rescue inconsistent batch shapes (failure is in `torch.stack`) | correct mechanism, confirmed by cell 21 error | ✅ |
| 29 | feeding `(B,C,1,1)` straight to `Linear` gives the `(2x1 and 2x1)` `addmm` error | printed error matches | ✅ |
| 32 | pre-flattened `(2,2352)` is silently accepted (`nn.Flatten` is a no-op); the real fragility is the hard-coded width (`3072` vs `2352`) | stdout `(2,1)`, no error; exercise cell 54 shows `(1x3072 and 2352x32)` | ✅ |
| 35 | `named_children()` yields 3 top-level parts and index names inside the `Sequential` | stdout lines match exactly | ✅ |
| 43 | "accuracy equal to a class frequency is a red flag" — `16/38`, `22/38` | 16/38 = 0.4211, 22/38 = 0.5789 | ✅ |
| 45 | identical probabilities across images = input-independent model | stdout shows eight `0.495`s under mixed labels | ✅ |
| 49 | one infected image slips below a higher threshold; accuracy is coarse on 38 images | cell 87 shows 0.80→15 flagged, recall 0.9375 | ✅ |
| 51 | `.grad` accumulates without `zero_grad` | `0.035460` → `0.070919`; with `zero_grad` both `0.035460` | ✅ |
| 58 | augmentation randomness is torch-RNG; a fresh process seeding only `torch.manual_seed(123)` reproduces `0.1665` | fresh subprocess → **0.1665**, `equal=False` | ✅ |
| 61 | the "same split" check depends on a fresh seed and equal lengths | printed `True`; index 190 = Uninfected | ✅ |
| 66 | same augmented data still yields `0.0` accuracy change (report the regime) | printed `0.0`; losses 0.0287 vs 0.0159 | ✅ |
| 68 | an augmented validation loader still "works" but its loss moves | `[(0.0476,1.0),(0.041,1.0)]`, `identical False` | ✅ |
| 75 | a transposed matrix swaps FP/FN; `confusion[target, prediction]` makes rows truth | code and printed matrix consistent (see A3 for the library attribution) | ✅ |
| 78 | `TP / max(TP+FP,1)` returns `0.0` (undefined precision looks terrible) | dense baseline prints precision `0.0000` with `TP+FP=0` | ✅ |
| 81 | indexing with a float score raises `IndexError: tensors used as indices must be long, int, byte or bool tensors`; float-vs-int comparison is fine | exact error printed in cell 74; comparison probe returns a bool | ✅ |
| 90 | `argmax` on `(B,1)` can never predict class 1, so accuracy collapses to the majority rate (`0.5789`) | `argmax` distinct `[0]`, accuracy **0.5789** | ✅ |
| 12/15/17/38/41/47/64/84/87 | remaining callouts are advice about the code just shown (class-order rename, train/eval mode, noisy-epoch early stopping, F1 harmonic mean, threshold freezing) | no behavioural assertion contradicted; each refers to code/output visible in the same lesson | ✅ |

## Prior QA findings (attempt 1) — resolution

| # | Previous failure | Status now | Evidence |
| ---: | :--- | :--- | :--- |
| F1 | cell 32 flatten/"wrong Linear" gotcha did not reproduce | **RESOLVED** | cell 32 now quotes the measured `(2,1)` no-op and moves the fragility to the width (`3072`); cell 54 reproduces the `addmm` mismatch |
| F2 | cell 35 `named_children` labels were indices, not attribute names | **RESOLVED** | cell 35 text now states `['base','connector','head']` and `['0'…'7']`, matching stdout verbatim; callout rewritten to "which parts does my model have" |
| F3 | cell 43 "`0.6947` is `ln 2` to three decimals" was wrong | **RESOLVED** | now "only `0.0016` above `ln 2 = 0.6931`"; measured Δ = 0.001553 |
| F4 | cells 2/10 claimed a `FAST_DEMO = False` real-dataset path that did not exist | **RESOLVED** | cells 2/10/1 now say the page ships only the fixture, that nothing downloads, and that `FAST_DEMO` only rescales the generator (`192` vs `27,558`); `FAST_DEMO` appears only in cell 1 |
| F5 | cell 2 "Five facts" vs eight quantities | **RESOLVED** | "Five printed lines pin eight facts" — 5 stdout lines, 8 enumerated quantities |
| F6 | cell 72 misattributed the model scored in cell 74 | **RESOLVED** | cell 72 now says "that same CNN — the model the next cell actually scores"; cell 74 scores `augmented_cnn` |
| A1 | stray `artifacts/fixtures/m03_02_tune/` | **CLEANED** | only `m03_02_blood_smears` (192) and `m03_02_toy_pipeline` (4) remain |

## Advisory (non-blocking; no rubric points lost)

- **A1 — Forward link (cell 94).** `m03_03_transfer_learning.ipynb` does not exist yet (`03_vision/` holds only `m03_01`, `m03_02`). The manifest `tasks/items/m03_03_transfer_learning.json` exists and the same forward-link pattern is used by other in-flight notebooks, so this is the house convention; the Integrator must re-check it once `m03_03` lands. The other 9 links resolve.
- **A2 — Line-count wording (cell 9).** "Four facts come out of a two-line call" — the four facts are right, but `ImageFolder(toy_root)` is a single line. Prose-only count claim (advisory per the rubric-5 scope); reword to "one call" if touched again.
- **A3 — Library attribution (cell 75).** "matching `torchmetrics` and `sklearn`": rows-as-truth matches `sklearn.confusion_matrix(y_true, y_pred)`, but `torchmetrics` documents rows as the *predicted* class and is not installed in this environment, so that half of the attribution is unverified. Soften to "matching `sklearn`" or drop the clause. It is provenance wording about an external library, not a claim about this notebook's executed output.
- **A4 — Micro-lesson cell size (cells 5, 8, 28).** STYLE_GUIDE §7 suggests 2–8-line toy cells; these are 22, 23 and 18 lines because each also provokes and catches its own error. They are still standalone toy-tensor lessons with a walkthrough before production use, so rubric 4 passes.
- **A5 — Heading depth.** Walkthrough sub-headings use `####` throughout, while STYLE_GUIDE §4 reserves `###` for sub-parts. Applied consistently in all four lessons and renders correctly; cosmetic.
- **A6 — Unused import (cell 1).** `from pathlib import Path` is never used (`Path(` appears 0 times). Harmless at runtime; remove if the setup cell is touched.
- **A7 — Hedged prediction (cell 66).** The callout predicts that halving `IMAGES_PER_CLASS` or growing the network "likely" makes augmentation help. No cell exercises that configuration, so it is a hedged prediction rather than a claimed result; acceptable as written, but do not strengthen the wording without running the experiment.

## VERDICT: PASS

Rubric 10/10. The notebook executes top-to-bottom on CPU in **10.7 s** (nb_tool; 11.8 s wall) with zero tracebacks, teaches all four required lessons at full depth (15,534 words; 6–11 code cells per lesson), places all three `owned_gap_apis` micro-lessons before production use, ends every lesson with Key Takeaway + Micro-Exercise + starter + `<details>` solution, passes the originality scan (0 twelve-gram overlap with PDF 140–174), keeps all artifact I/O behind `get_artifacts_dir()` and its device behind `get_device()`, and honours file ownership with a clean `artifacts/tmp/`. Every one of the 6 blocking findings from the failed first review is fixed and independently re-verified, and every quoted number and gotcha in the page reproduces against executed stdout. Only advisory polish remains (A1–A7).

**Blocking fixes: none.**

Transition: `ready_to_integrate`.

---

*Reviewer note: QA changed no notebook prose or code, no `src/`, `tests/`, `scripts/`, or governance files. The only notebook write was the mandated `nb_tool.py execute` output refresh (2026-12-13 00:16 local), plus gitignored fixture regeneration under `artifacts/fixtures/`.*

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition). Re-verified after the author's Markdown-only fix to cell 36; the earlier blocking finding is resolved.

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** — blocking finding from the first review resolved |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 03_vision\m03_02_cnn_classification.ipynb (kernel=llm-reasoning-lab, code=33, cells=95)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 33/33 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cells 0, 3, 36 and 55 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 0 old-M0 page citations remain; 14/14 relative links resolve |
| Rewritten link labels | **PASS** — `06_data_loaders` -> **1.8 Training an MLP on handwritten digits**; `05_neural_networks` (`nn.Sequential`) -> **1.5 Stacking neurons into a multilayer perceptron**; cell 36's training-loop citation -> **1.3 Loss, gradients, and the first learning step**. Target headings verified verbatim; M1.1 §1.3 teaches the `zero_grad -> forward -> loss -> backward -> step` rhythm |
| Referenced gap APIs | **PASS** — `DataLoader` (owner `m01_02_mlp_multiclass`, §1.8) has a reminder + resolving owner link; non-M0 owner links preserved: `nn.Conv2d` -> `m03_01_convolutions`, `data augmentation` -> `m02_02_regularization` |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0, 3, 36 and 55 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references and the cell-36 fix.

**Findings:** none blocking. The first-review finding — Markdown cell 36's stale “the training-loop page” citation — is resolved: the sentence now reads “The training loop is the same five-step rhythm you met in [1.3 Loss, gradients, and the first learning step](../01_learning/m01_01_neuron_classification.ipynb), now applied to batches of images…”. The link resolves to M1.1 §1.3, which teaches that rhythm; code/outputs were untouched and nothing was re-executed. The two remaining “previous page” mentions in cells 33/35 refer to the still-present M3.1 page (`m03_01_convolutions.ipynb`), not to M0.
