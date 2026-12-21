# QA Review — `m04_02_unet_segmentation` (attempt 3, after Debugger fix + author recheck)

- **Task:** M4.2 U-Nets and Semantic Segmentation — [`04_representation/m04_02_unet_segmentation.ipynb`](../../04_representation/m04_02_unet_segmentation.ipynb)
- **Book slice:** `dl`, PDF pages 241–280 (printed 211–250) — matches manifest `page_start/page_end` and `printed_pages`; page headers verified in the extracted text (`211 … 239`, `241 … 249`)
- **Reviewer (QA):** `qa-m04-02-final`; `author_history[-1]` = `author-recheck-m04-02` → fresh, not the author, not a prior reviewer
- **Attempt:** 3 of `max_attempts` 3 · **Promoted module / test:** none (`promoted_module: null`, `test_file: null`)
- **VERDICT: PASS — 10/10.** The previously blocking rubric-5 defect is genuinely fixed and independently reproduces; every other gotcha, quoted output and starter solution reproduces; the optional `FAST_DEMO = False` branch runs end-to-end.

Cell indices below are **0-based over all 63 cells** (same convention as `nb_tool.py read-outputs`, e.g. `[01]` = setup cell).

---

## 1. Mechanical checks (measured on this host, `torch 2.15.0+cpu`)

| Check | Command | Result |
| :--- | :--- | :--- |
| Execute (CPU) | `nb_tool.py execute … --device cpu --timeout 60` | **PASS — 9.8 s tool-reported / 11.26 s wall**; 21/21 code cells executed; 0 tracebacks |
| Validate | `nb_tool.py validate … --require-executed` | `PASS … (kernel=llm-reasoning-lab, code=21, cells=63)` |
| Stats | `nb_tool.py stats … --json` | snapshot below |
| Read outputs | `nb_tool.py read-outputs …` | all 21 executed code cells carry outputs; `execution_count` is exactly 1…21 in cell order; the 4 starter cells (15, 34, 46, 60) are intentionally unexecuted |
| Runtime (re-run) | second `execute` after the `FAST_DEMO=False` audit (fixture restore) | 7.8 s tool / 8.94 s wall, identical stdout |
| Determinism | in-process replay of all 17 executed non-starter code cells, captured stdout diffed to stored outputs | **0 mismatching cells** (17/17 byte-identical) |
| Else branch | scratch copy with only `FAST_DEMO = True → False`, `execute --device cpu --timeout 900` | **PASS — 218.0 s tool / 219.1 s wall**, 21/21 cells, 0 tracebacks (§5) |
| Ruff / pytest | n/a | task sets no `promoted_module` / `test_file` → no INTERFACES/ruff/pytest obligation |

`requires_fast_demo` is `false`, so the < 60 s floor is not mandatory here; the default path finishes in 9.8 s anyway, offline, with no API keys.

### Stats snapshot (current file)

```json
{
  "total_cells": 63,
  "markdown_cells": 42,
  "code_cells": 21,
  "markdown_words": 11917,
  "avg_words_nontrivial_markdown": 283.7,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 21,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "04_representation\\m04_02_unet_segmentation.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

---

## 2. Rubric table (10 points)

| # | Check | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | nbformat v4 / kernel `llm-reasoning-lab` / no JSON corruption | **PASS** | `nbformat 4.5`; `kernelspec.name = llm-reasoning-lab`; 63 cells, 21 code; `validate --require-executed` PASS; execution counts `[1…21]` in order |
| 2 | Clean top-to-bottom CPU run, 0 tracebacks, < 60 s when `requires_fast_demo` | **PASS** | 9.8 s tool / 11.26 s wall; `tracebacks: 0`; 21/21 executed; cell 1 prints `torch: 2.15.0+cpu` / `device: cpu`; no `.cuda()`, no network, no API keys, no downloads |
| 3 | All `required_lessons`, full incremental depth, no stub tail, no >40-line wall | **PASS** | Lessons at cells **3** (`## 4.5 Semantic segmentation with U-Nets`), **17** (`4.6 Skip connections and multi-scale features`), **36** (`4.7 Segmentation losses and IoU`), **48** (`4.8 Counting objects from segmentation masks`) — all four titles exact. Per-lesson md words 2 542 / 3 577 / 2 196 / 2 992 (total 11 917 ≫ 4-lesson floor 1 600); code cells per lesson 5 / 6 / 4 / 5; longest code cell 33 lines (cell 28) < 40 and digested line-by-line in cell 29; `stub_markers: []` |
| 4 | `owned_gap_apis` toy micro-lessons before production use; `referenced_gap_apis` reminder + working link | **PASS** | **skip connections**: md 18 → toy 19 (`(1,2,4,4)` add + both `RuntimeError`s + `torch.cat` → `(1,4,4,4)`) → walkthrough 20, all before first model use in 28. **`F.interpolate`**: md 21 → toy 22 (`2×2` patch, nearest/bilinear shapes, dtype error) → walkthrough 23, before 28. **IoU metric**: md 39 → definition cell 40 → walkthrough 41, before production use in 43. `nn.Conv2d` / `nn.ConvTranspose2d`: one-line reminders **with relative links** in cell 0 (`## Previously learned features used`) and cell 24. All **15/15** relative links resolve on disk (0 missing) |
| 5 | Walkthroughs accurate; **claims about executed behaviour/output match stdout**; reproducing gotcha | **PASS** | 17/17 replayed code cells reproduce stored stdout byte-for-byte; of 155 quoted fenced lines, all **92 stdout lines match**, the rest are the 7 ASCII diagrams + 4 expected-output blocks (all re-run, §3); **16/16 `Watch out` gotchas reproduce** (§4); all 4 starter solutions reproduce exactly. The attempt-2 blocker (cell 10) is **fixed and re-measured** (§3). Remaining items are prose-precision advisories only (A1–A6, §6) and none contradicts a printed value |
| 6 | Key Takeaway + Micro-Exercise + starter + `<details>` per lesson | **PASS** | `### Key takeaway` + `### Try it yourself` at **14 / 33 / 45 / 59**; starter stubs at **15 / 34 / 46 / 60** (exactly one per lesson, one-line `# Your code here`); `details_blocks: 5`, open/close balanced (`5 / 5`); wrap-up book exercises in cell 62; `Watch out` callouts per lesson 4 / 5 / 3 / 4 |
| 7 | Fresh original prose, ASCII diagrams on shape/flow, balanced renderable LaTeX | **PASS** | 8-/10-/13-gram overlap with `dl` pp. 241–280 prose: **0 shared** (12 381 book words vs 10 100 notebook prose words); longest shared verbatim word run = **0**; 7 aligned ASCII diagrams at cells **3, 11, 17, 24, 27, 36, 48** (≥1 per lesson, ≥3 per notebook); `$`/`$$` balanced in all 42 md cells (display math only cells 11, 36). Book facts spot-checked and faithful: p. 243 “20 high-quality ssTEM images, each with 1024×1024”, *Drosophila* ventral nerve cord; p. 246 Jaccard/IoU; exercise “5-1 … removing the skip connection”; exercise “5-4 … classes are highly unbalanced”; Listing 5-11 early stopping; Listing 5-27 counts cells with connected components; `mae`/`mpe` |
| 8 | `get_artifacts_dir()`, `get_device()`, `FAST_DEMO` + valid `else:` | **PASS** | cell 1 `set_seed(123)`, `DEVICE = get_device()`, prints version+device; cell 6 fixture at `get_artifacts_dir()/fixtures/m04_02_tissue/tissue_patches.pt` (289.9 KiB) saved **and reloaded** through the same `.pt` loader path; no absolute paths, `os.chdir`, `sys.path`, bare `except`, or hardcoded `.cuda()`; `else:` branch complete and **executed end-to-end offline in 218.0 s** (§5) |
| 9 | Strict ownership; promoted module/test match INTERFACES + ruff/pytest + wrap-up equality | **PASS (n/a)** | no `promoted_module` / `test_file` → no INTERFACES.md, ruff, pytest or wrap-up-library obligation; the only `from_scratch_lib` import is `common` |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` clean | **PASS** | `books/` mtime 2026-12-12 13:13 (read-only, unchanged); `AGENTS.md` 13:22, `CURRICULUM.md` 13:21, `INTERFACES.md` 22:17, `pyproject.toml`/`uv.lock` 13:22, `.agents/roles` 11-12 — all predate the author window (22:52–22:57Z), so untouched by this task; `PROGRESS.md` 04:18 local is Integrator render output, not an author write; `artifacts/tmp/m04_02_unet_segmentation` absent; every QA scratch file/dir I created was deleted (§7) |

---

## 3. The fixed claim, re-measured independently (rubric 5)

**Attempt-2 blocker B1** was cell 10’s assertion that the all-zero-logit loss is “lower when [the mask is] not [balanced]”. Cell 10 was rewritten by `dbg-m04-02-1`. I re-derived every assertion in the new paragraph from scratch (`logits = torch.zeros(2, 3, 32, 32)`, the notebook’s own fixture):

```text
mask class fractions (imbalanced, cell 9) : [0.814, 0.103, 0.083]
zeros logits, imbalanced mask             : 1.098612
zeros logits, balanced mask (683/683/682) : 1.098612
zeros logits, all-background mask         : 1.098612
ln(3)                                     : 1.098612
softmax(zeros) at one pixel, all 3 classes: 0.333333
per-pixel loss, every class               : 1.098612
weighted CE on the zero map, weights [0.18, 1.34, 1.48]:
  imbalanced / balanced / all-background : 1.098612 / 1.098612 / 1.098612
```

So cell 10’s new sentences are all backed:

- “exactly `ln(3) = 1.0986` … a probability of `1/3` for every class at every pixel” — ✅ exact.
- “The same `1.0986` comes out for this imbalanced mask, for a perfectly balanced one, and for an all-background one” — ✅ exact equality on all three.
- “What imbalance changes is the loss of a model that has learned the class priors … its average loss falls as the rare classes shrink, while its pixel accuracy stays capped at the majority fraction” — ✅ reproduced with a prior-projection model: loss `−Σ f ln f` = 0.625 on the imbalanced frame, 1.0986 on a fully balanced mask, 0.000 all-background; accuracy equals the majority fraction (0.806 on the imbalanced frame, 1.000 all-background).
- “the baseline to beat there is the untrained head’s own `1.061`, a different model that produces real scores” — ✅ cell 37 prints `F.cross_entropy : 1.061` and `unweighted loss: 1.061 | weighted loss: 1.1967`.

The two clauses the old review asked to delete (“lower when it is not [balanced]”, the majority-class explanation attached to the zero map) are gone from the cell.

Targeted re-check of the numbers this report leans on (fresh stdout, after the final restore run):

```text
fixture: tissue_patches.pt | 289.9 KiB      loss with the real mask: 1.0986
U-Net parameters  : 26731                   baseline parameters: 23851
grad norm ratio, with skips / without skips: 45.4
F.cross_entropy : 1.061                     weighted loss: 1.1967
epoch 6: loss=0.8074 train mIoU=0.460 val mIoU=0.466
final validation mIoU: 0.466                no index= -> one pooled point: (14.1, 18.7)
mean absolute count error: 2.17
```

---

## 4. Gotcha reproduction audit — every `> **Watch out:**` re-run

| Cell | Claim | Re-run result | Verdict |
| ---: | :--- | :--- | :--- |
| 5 | imbalance is mild, “about four fifths” | 847/1024 = 0.827 per frame; 0.801 dataset-wide | ✅ |
| 7 | `torch.bincount` without `minlength` returns a shorter list | `[3, 1]` (len 2) vs `[3, 1, 0]` (len 3) | ✅ |
| 10 | “a loss is not a score … can be small while the mask is entirely wrong if the classes are unbalanced” | executed support: collapsed head accuracy 0.086 at loss 1.061 (cell 12/13); prior-leaning model loss 0.625 with no object pixel labelled — claim holds in the re-runnable sense; wording loose (A1) | ✅ (advisory wording) |
| 13 | `argmax(dim=0)` on `(4,3,32,32)` silently returns `(3,32,32)` | `(3, 32, 32)`, `torch.int64`, no error | ✅ |
| 20 | `cat` is strict except on the named axis; adding needs equal shapes | both exception strings appear verbatim in stdout | ✅ |
| 23 | `align_corners` controls the bilinear row; `False` gives the `1.0`/`2.0` clamping ends | omitted flag and `ac=False` both give `[1.0, 1.25, 1.75, 2.0]`; `ac=True` gives `[1.0, 1.33, 1.67, 2.0]`; signature default is `None` (A2 wording nit) | ✅ |
| 26 | one missing `padding=1` shrinks `8×8 → 6×6` | `(2, 4, 6, 6)` | ✅ |
| 29 | a `DoubleConv` on the decoder would work | `DoubleConv(48,16)` on `(2,48,16,16)` → `(2,16,16,16)` | ✅ |
| 32 | a second `backward()` doubles `.grad`; `set_to_none` leaves `None` | `0.00273 → 0.005461`, ratio `2.0`; `grad is None: True` | ✅ |
| 38 | passing probabilities double-softmaxes | `1.0876` vs `1.061` | ✅ |
| 41 | plain `np.mean` poisoned by `nan` | `np.mean → nan`, `np.nanmean → 0.556` | ✅ |
| 44 | six epochs is a budget, not a recipe | `EPOCHS = 6`, `len(loader) = 3` | ✅ |
| 50 | default `ndi.label` structure is a silent 4-connected cross | `generate_binary_structure(2,1)` = cross; default 3 vs 8-conn 2 on the diagonal toy | ✅ |
| 53 | without `index=` all labels > 0 collapse into one pooled centre, background excluded | `(14.1, 18.7)`; mean of **all** pixels incl. background would be `(15.5, 15.5)`; per-object with `index=` = 3 pairs | ✅ |
| 56 | `argmax` class ≠ `p > 0.5`, and the `0.5` counts coincide | 1217 vs 1216 interior pixels; counts equal `[1,1,1,1,2,1]` | ✅ |
| 58 | `axline([0,0],[1,1])` is the identity line in data coordinates | `AxLine`, data `([0,1],[0,1])`; two overlapping dots → 1 component | ✅ |

The four unexecuted starter solutions (cells 16, 35, 47, 61) were executed after the replay and each reproduced its `Expected output` block line-for-line (`match=True` ×4).

---

## 5. `FAST_DEMO = False` end-to-end (optional `else:` branch)

Scratch copy `artifacts/tmp/qa_m04_02_else/m04_02_unet_segmentation.ipynb` with only `FAST_DEMO = True → False` changed, executed `--device cpu --timeout 900` from inside the repo: **completed end-to-end in 218.0 s (219.1 s wall), 21/21 cells, 0 tracebacks**, `validate --require-executed` PASS.

- Config printed exactly as cell 2 describes the `else:` branch: `frame side: 96 | pairs: 400 | classes: 3`, `base channels: 32 | epochs: 40 | batch: 16`.
- Full 40-epoch log; `final validation mIoU: 0.768`; counts computed on **382** validation frames; cell 57 plots 382 points; `first decoder conv wants: 192 channels = 128 + 64` (consistent with `base = 32`); fixture becomes 43 201.9 KiB.
- The fixed claim still holds in the `else:` branch: `loss with the real mask: 1.0986` (= ln 3).
- Afterwards I restored the default `24×32` fixture (289.9 KiB) by re-executing the real notebook (7.8 s, identical outputs). No default-path walkthrough is contradicted by the `else:` run — every quoted output belongs to the `FAST_DEMO` path.
- One carried design nit (A5): the split `torch.arange(18)` / `torch.arange(18, N_SAMPLES)` becomes **18 train / 382 validation** in the `else:` branch, so cell 42’s “18 training frames and 6 validation frames” is true only for the fast path. `requires_fast_demo` is `false` and the branch is optional, so this is advisory, not a rubric failure.

---

## 6. Advisories carried from attempt 2 (non-blocking under the rubric-5 scope)

None of these contradicts an executed value; they are prose-precision items the next author pass should absorb opportunistically.

- **A1 — cell 10 `Watch out`.** “can be small while the mask is entirely wrong *if the classes are unbalanced*” is still loosely attached to imbalance; the executed support is the collapsed head (`0.086` accuracy at `1.061`) plus the prior-leaning model. Suggest re-pointing it at that.
- **A2 — cell 23 `align_corners=False` “the default”.** `inspect.signature(F.interpolate).parameters["align_corners"].default` is `None`; omitting the flag reproduces the `False` row exactly. Reword to “the effective default”.
- **A3 — cell 32 “the same loss”.** Stdout prints `1.0905` vs `1.0739` (separately initialised models); say “the same loss *function*”. All numbers the cell actually quotes (`0.002730`, `0.000060`, `45.4`, `2.0`, `None`) reproduce.
- **A4 — cell 51 “`center_of_mass` computes it per label”.** True when `index=` is passed; cell 52/53 execute and explain both behaviours correctly. Add “when you pass `index=`” to 51 so cells 51/53 cannot be read as contradictory.
- **A5 — cell 43 split does not scale with the `else:` branch** (18/382 measured). Derive `n_train = int(0.75 * N_SAMPLES)` if the `else:` branch is meant to be representative.
- **A6 — cell 2 wording.** Calls the `else:` branch “the faithful configuration” while cell 1 itself honestly calls 96×96 “the CPU-scale stand-in” for the book’s 1024×1024.
- **A7 — page/provenance.** Cell 3’s “20 manually annotated electron-microscopy images of *Drosophila* nerve cord” matches p. 243; no action.

---

## 7. Ownership / scratch

- Wrote only: refreshed outputs of `04_representation/m04_02_unet_segmentation.ipynb` (via `nb_tool execute`), this report, and QA scratch under `artifacts/tmp/` (deleted before transition).
- No notebook prose/code edit, no `src/`, `tests/`, `books/`, governance or `PROGRESS.md` write, and **no git command** was run.
- `books/` and all governance files carry mtimes that predate the author window; `artifacts/tmp/m04_02_unet_segmentation` is absent; my `qa_*` / `dl_p*` scratch files and the `qa_m04_02_else` directory were removed after verification.

---

## 8. Verdict

**VERDICT: PASS** — rubric points: **10 PASS / 0 FAIL**.

Attempt 3 resolves the sole blocker of attempt 2 with an honest, measurable correction: the all-zero-logit cross-entropy is exactly `ln(3) = 1.0986` regardless of class balance (verified on imbalanced, balanced and all-background masks, and under class weighting), and the genuine imbalance lever is now attributed to a prior-leaning model whose loss falls (`0.625 → 1.0986 → 0.000`) while its accuracy stays at the majority fraction — exactly what the §6 text now says. The earlier fixes also still hold (cell 53 `center_of_mass` reproduces; cell 0 has `## Previously learned features used`).

Beyond the fix: all four required lessons are taught at depth (11 917 md words, 5/6/4/5 code cycles, 16 gotchas, 5 `<details>` solutions, exactly 4 starters), all three owned gap APIs get toy-tensor micro-lessons before production use, all 15 relative links resolve, the prose is original against the book (0 shared 8-grams), the page range matches (PDF 241–280 / printed 211–250), the notebook runs offline in 9.8 s on CPU with zero tracebacks, and the optional `FAST_DEMO=False` branch runs end-to-end in 218.0 s.

Transition: `in_review → ready_to_integrate`.
