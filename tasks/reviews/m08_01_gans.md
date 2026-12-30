# QA Review — `m08_01_gans` (M8.1 Generative Adversarial Networks)

| Field | Value |
| :--- | :--- |
| Task | `m08_01_gans` — M8.1 Generative Adversarial Networks |
| Notebook | `08_generative/m08_01_gans.ipynb` |
| Manifest | `tasks/items/m08_01_gans.json` (book `dl`, PDF pages 406–423, printed 376–393) |
| Reviewer | `qa-wf19-m08_01_gans` (independent; `author_history[-1]` = `author-wf19-m08_01_gans`) |
| Claim | `task_ctl.py claim --role qa` → status `in_review` at 2026-12-12T22:15:57Z |
| Attempt | 2 of 2 (re-review after the rubric-5 fixes) |
| Promoted module / test | none (`promoted_module: null`, `test_file: null`); `INTERFACES.md` states M8 promotes nothing → no ruff/pytest for this task |
| Verdict | **PASS (10/10)** — all three previous rubric-5 defects verified fixed; no new executed-output contradiction found |

## Measured execution

```text
$ uv run python scripts/nb_tool.py execute 08_generative/m08_01_gans.ipynb --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\08_generative\m08_01_gans.ipynb in 25.5s (device=cpu, timeout/cell=60s)
WALL_CLOCK_SEC: 26.59
```

- Runtime: **25.5 s** (nb_tool), **26.6 s** wall clock, CPU only. Budget 60 s → PASS with ~34 s headroom.
- 41/41 code cells executed, **0 tracebacks** (four deliberate `try/except` demos at cells 20, 41, 49, 83; no stderr/warning streams anywhere).
- `torch: 2.15.0+cpu`, `device: cpu`; `set_seed(123)` 43×, 34 `.to(DEVICE)`, no `.cuda()`, no absolute paths.
- **Determinism**: two independent fast executions (QA run at 03:46 and a second full replay) produced byte-identical stdout for all 41 code cells except the four printed `training seconds:` lines (wall-clock noise, never quoted in prose). Numbers also match the author-run outputs recorded in the previous review → stable across runs.

```text
$ uv run python scripts/nb_tool.py validate 08_generative/m08_01_gans.ipynb --require-executed
PASS 08_generative\m08_01_gans.ipynb (kernel=llm-reasoning-lab, code=41, cells=111)
```

## `stats --json` snapshot

```json
{
  "total_cells": 111,
  "markdown_cells": 70,
  "code_cells": 41,
  "markdown_words": 15937,
  "avg_words_nontrivial_markdown": 227.7,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 41,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "08_generative\\m08_01_gans.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

`nbformat 4.5`, kernelspec `llm-reasoning-lab` (display `Python (llm-reasoning-lab)`).

## 10-point rubric

| # | Check | Result | Evidence |
| ---: | :--- | :---: | :--- |
| 1 | Valid nbformat v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → PASS; 111 cells / 41 code; `nbformat 4.5`; JSON parses cleanly. |
| 2 | Clean top-to-bottom CPU run, 0 tracebacks, <60 s | **PASS** | 25.5 s nb_tool / 26.6 s wall; 41/41 executed; `stats.tracebacks = 0`; no stderr streams. Deterministic across two runs (only `training seconds` varies). |
| 3 | All `required_lessons` present, full depth, no rushed tail, no stubs, no >40-line wall | **PASS** | Headings at cells 3, 25, 48, 82 = 8.1–8.4 exactly. Per-lesson MD words 2603 / 3287 / 4792 / 4651; non-starter code cells 6 / 8 / 12 / 10. Stub markers `[]`. Longest code cell = 37 lines (cells 49, 52, 96), under the 40-line ceiling. |
| 4 | `owned_gap_apis` JIT micro-lessons; `referenced_gap_apis` reminder + working link | **PASS** | `nn.BCEWithLogitsLoss`: cells 4 (what/why) → 5 (12-line toy, prints logits/sigmoid/loss/manual-formula/`allclose`) → 6 (walkthrough) before first production use at cell 8. “Adversarial loss”: cells 7–9 (one fake logit, two targets, three regimes, `assert`-free computed equilibrium) and 13–15 (two gradients on one logit) before the training loop. “Generator/discriminator”: roles + ASCII diagram at cell 3, toy two-target demonstration at cell 8, architecture prose/idioms at cells 25/33/38. `nn.Conv2d` / `nn.ConvTranspose2d` get one-sentence reminders with links at cell 25 (and cell 0); both link targets exist on disk. |
| 5 | Accurate walkthroughs; executed claims match stdout; reproducing gotchas | **PASS** | All 132 quoted non-diagram lines of the 37 walkthrough fences match executed stdout verbatim (automated check, 0 mismatches). All four `<details>` solutions re-run in a scratch kernel and reproduced exactly (cells 24, 47, 81, 109). Every gotcha re-checked: dtype errors (cell 20), shape `ValueError` (cell 41), double backward `RuntimeError` (cell 49), train/eval BatchNorm (cell 43), embedding float-index error (cell 83), label-map size coupling (cell 94 — reproduced independently: `Sizes of tensors must match … Expected size 16 but got size 8`). The three prior contradictions (cells 68, 97, 104/106) are fixed and re-verified below. |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + `<details>` | **PASS** | 8.1: cells 22–24; 8.2: 45–47; 8.3: 79–81; 8.4: 107–109. `starter_code_cells = 4` (cells 23, 46, 80, 108, comment-only); `details_blocks = 5` (4 lesson solutions + wrap-up exercises in cell 110). |
| 7 | Fresh original prose; ASCII diagrams; balanced LaTeX | **PASS** | 8-gram overlap vs `dl` pages 406–423: **2 of 16,554** shingles, both necessary references (`log D(x) … log(1−D(G(z)))` equation OCR; `loss(fake_output, torch.ones_like(...))` cited Listing 9-9 code). Diagrams at cells 3 (game), 25 (G/D stacks), 48 (4-phase loop), 82 (cGAN channels) = 4 ≥ 3, ≥1 per lesson. LaTeX `$`/`$$` balanced in all 70 MD cells (0 problems). |
| 8 | `get_artifacts_dir()`, `get_device()`, valid `FAST_DEMO` + `else:`, offline | **PASS** | Fixture built/saved/loaded through `get_artifacts_dir()/fixtures/m08_01_digits` (cells 29, 31); `get_device()` and printed device in setup. `FAST_DEMO=True` (16 px, latent 16, 600 images, 6/30/30 epochs, 32 ch) with a complete `else:` (latent 100, 6000 images, 20/60/10 epochs, 64 ch), documented at cells 2, 26. No network APIs (`requests`/`urllib`/`hf_hub`/`http`/`open(`/`download` all absent). **Scratch `FAST_DEMO=False` run executed end-to-end** (see below). |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md` | **PASS** | No promoted module/test; `INTERFACES.md:12-13` confirms M8 promotes nothing, and `src/`/`tests/` contain no GAN module. `08_generative/` contains only this task’s notebook. No file outside `owned_files` carries an author-window mtime (only another task’s queue manifest at that time, written by `task_ctl`, not this author). |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 11-12 / 12-12 13:13 (predate the author window). `AGENTS.md`, `CURRICULUM.md`, `pyproject.toml`, `src/.../common.py` predate it; `INTERFACES.md` (22:17) and `STYLE_GUIDE.md` (23:43) were edited by the Orchestrator after the author transitioned (the rubric-5 scope change), not by this author. `artifacts/tmp/` holds no `m08_01_gans` directory; the QA scratch copies were deleted before this report. |

## Previous blocking fixes — re-verified against freshly executed stdout

| Prior defect | Current cell | Stdout (executed) | Current prose | Fixed |
| :--- | :---: | :--- | :--- | :---: |
| Label `9` template match misread as `3` | 104 | `requested -> best-matching real digit: [0, 1, 3, 3, 4, 5, 6, 1, 6, 5]` | “The four misses are `2 → 3`, `7 → 1`, `8 → 6` and `9 → 5`” | ✓ |
| Same misreading repeated | 106 | same matrix (index 9 → `5`) | “(`2` matching `3` and `9` matching `5`)” | ✓ |
| `0.122` called “smallest in the table” | 68 | table: `0.122, 0.272, 0.216, 0.159, 0.126, 0.094` | “the second smallest of the six snapshots — only the collapsed epoch-`30` state at `0.094` is lower” | ✓ |
| “Every batch contains several of each digit” | 97 | first batch labels contain all ten digits; independently rebuilt fixture + `set_seed(123)` + `DataLoader(shuffle=True)` reproduces the printed list exactly (5 of 19 batches miss ≥1 digit, so the old blanket claim was false) | “the batches are not label-sorted — the first batch printed in lesson 8.2 already contains all ten digits” | ✓ |

## Scratch run with `FAST_DEMO = False` (faithful `else:` branch)

A copy of the notebook with `FAST_DEMO` flipped to `False` was executed in a scratch kernel under `artifacts/tmp/` (deleted afterwards):

```text
$ jupyter nbconvert --execute --ExecutePreprocessor.timeout=3600 else_branch.ipynb
image size: 16 | latent dim: 100 | images: 6000
batch: 128 | first GAN: 20 epochs | collapse run: 60 epochs
images: (6000, 1, 16, 16) | dtype: torch.float32
per-digit counts: [600, 600, 600, 600, 600, 600, 600, 600, 600, 600]
fixture: seven_segment_digits_16.pt | 6048.9 KiB
training seconds: 42.04          # 20-epoch GAN
training seconds: 79.59          # 60-epoch collapse run
training seconds: 23.72          # 10-epoch conditional GAN
```

- **41/41 code cells executed, 0 errors, wall clock 180.1 s** — the `else:` branch is real, not a stub: the full 6000-image / latent-100 / 64-channel / 20-60-10 configuration runs end-to-end through generator, discriminator, collapse diagnostics, soft-label study, classifier judge and conditional GAN.
- The scratch run overwrote the shared fixture with 6000 images; QA restored and re-verified the 600-image fixture (621,285 bytes) afterwards, and the on-disk notebook outputs correspond to the FAST_DEMO run.
- Flipping `FAST_DEMO` costs ~180 s — far over the 60 s budget, but `requires_fast_demo` is `false` for this task, so that is an expected property of the faithful branch, not a defect.

## Cross-checked quoted numbers (30 claims, executed stdout)

| # | Claim (cell) | Quoted | Executed stdout / recomputation | OK |
| ---: | :--- | :--- | :--- | :---: |
| 1 | Setup (2) | `16 / 16 / 600`, `32 / 6 / 30` | identical | ✓ |
| 2 | Fused BCE (6) | `1.7955`, probs `[0.1192, 0.5, 0.7311, 0.9526]` | identical; terms 2.127 + 0.6931 + 1.3133 + 3.0486 = 7.1822 → 1.7955 | ✓ |
| 3 | Three regimes (9) | `0.0025 / 6.0025`, `4.0181 / 0.0181`, `0.6931 / 0.6931` | identical | ✓ |
| 4 | Equilibrium (12) | `0.6931` = ln 2, not 0.5 | `p=0.5 → 0.6931`; `ln 2: 0.6931` | ✓ |
| 5 | Two gradients (15) | `+0.6225`, `-0.3775`, `sigmoid(0.5)=0.6225` | `dL_D/dlogit: 0.6225`, `dL_G/dlogit: -0.3775` | ✓ |
| 6 | Double sigmoid (18) | `0.316` vs `0.0101`, logit `4.5951`, `sigmoid(0.99)=0.729` | `0.316`, `0.0101`, `[4.5951, 4.5951]`; independent recompute `sigmoid(0.99)=0.7291`, `−log = 0.316` | ✓ |
| 7 | Target-dtype errors (21) | both messages verbatim | `result type Float can't be cast…` / `Found dtype Long but expected Float` | ✓ |
| 8 | Fixture (30) | `(600,1,16,16)`, `606.7 KiB`, sixty per digit | identical (fixture rebuilt independently: same shape/range/counts) | ✓ |
| 9 | Batch bookkeeping (32) | `19` batches, last `24`, first-batch label list, `600 = 18×32+24` | identical; QA-rebuilt fixture + `set_seed(123)` reproduces the 32 printed labels exactly | ✓ |
| 10 | Generator params (35) | `46225`, `(256,16)`, `(64,32,4,4)` | identical; hand sum 4352+512+32800+64+8208+32+257 = 46225 | ✓ |
| 11 | Output range (37) | `-0.994 to 0.999` | identical | ✓ |
| 12 | Discriminator params (40) | `34529`, `(32,1)→(32,)` | identical; 544+32832+128+1025 = 34529 | ✓ |
| 13 | Shape mismatch (42) | `0.7154`, `ValueError` text | identical | ✓ |
| 14 | train/eval BatchNorm (44) | `0.9613`, `False` | identical | ✓ |
| 15 | detach experiment (50) | `RuntimeError` text, `1.6171 / 0.7861` | identical (message printed without trailing period, as quoted) | ✓ |
| 16 | First GAN log (56) | `0.3997→0.1146`, `1.3019→2.5895`, plateau `0.1487/0.1406/0.1448` | identical | ✓ |
| 17 | Judge (59) | `9930` params, `1.0`, `0.1`, “less than a third” | identical; 9930/34529 = 0.288 | ✓ |
| 18 | Baseline diversity (63) | `[2,0,0,5,0,2,1,0,13,7]`, `6`, `0.43` = 13/30, `0.419`, `0.257`, `6.2` | identical | ✓ |
| 19 | Long run (66) | `0.0108`, `4.8816`, “seven times” 0.6931 | identical; 4.8816/0.6931 = 7.04 | ✓ |
| 20 | Collapse table (68) | six rows quoted verbatim; `0.122` second smallest; `0.094` lowest; `0.272→0.094` “almost two thirds” | identical; 1 − 0.094/0.272 = 65.4% | ✓ |
| 21 | Objectives table (73) | `0.999955 / 0.000045`, `0.002473`, `-6.002476` | identical | ✓ |
| 22 | Soft-label run (76/78) | `0.4583 → 0.4012`, `1.6538` vs `3.7634`, `0.98 → 0.44`, distinct `2 → 3` | identical | ✓ |
| 23 | Soft-label ceiling (99) | best achievable ≈ `0.325` on each half | expected BCE at p=0.9 vs target 0.9 = 0.325 | ✓ |
| 24 | Conditional generator (87) | `48353` = `46225 + 80 + 2048` | identical; 8×256 = 2048 | ✓ |
| 25 | Conditional discriminator (94) | `37425` = `34529 + 2896`; `2304` projection; `512` extra conv weights | identical; 80+2304+512 = 2896 | ✓ |
| 26 | Conditional log (99) | `0.6382 … 0.7762`, generator “near a third” | identical | ✓ |
| 27 | Template report (104) | `[0,1,3,3,4,5,6,1,6,5]`, `6 out of 10`, `0.698 / 0.409`, gap `0.29`, `119 out of 200`, chance `20`, `16.74 / 1.62` | identical; 0.698−0.409 = 0.289; 119/200 = 59.5% ≈ 60% | ✓ |
| 28 | Solution cell 24 | `1.7201`, `1.7201`, `1.7201`, `0.2201` | re-run: exact | ✓ |
| 29 | Solution cell 47 | `2056`, `516`, `2572`, shapes `(1,16,2,2)/(1,8,4,4)/(1,4,8,8)` | re-run: exact | ✓ |
| 30 | Solutions 81 / 109 | epoch-5/30 rows; `2→` twenty `8`s, `7→` twenty `1`s, `8→` nineteen `6`s + one `8`, `9→` twenty `5`s | re-run: exact (also consistent with `119/200` and the template matrix) | ✓ |

Deliberate gotchas (cells 20, 41, 49, 83) fire with the quoted exception text verbatim; the only watch-out without a dedicated demo cell (94) still reproduces when re-run.

## Per-lesson structure

| Lesson | Cells | MD words | Non-starter code cells | `Watch out` | Diagrams | Takeaway / Try-it | Starter | `<details>` | Max code lines |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 8.1 The adversarial game | 3–24 | 2603 | 6 | 2 | 1 | 1 / 1 | 1 | 1 | 12 |
| 8.2 Generator and discriminator networks | 25–47 | 3287 | 8 | 4 | 1 | 1 / 1 | 1 | 1 | 30 |
| 8.3 Training stability and mode collapse | 48–81 | 4792 | 12 | 3 | 1 (loop flow, cell 48) | 1 / 1 | 1 | 1 | 37 |
| 8.4 Conditional GANs | 82–110 | 4651 | 10 | 3 | 1 (cGAN channels, cell 82) | 1 / 1 | 1 | 2 (lesson + wrap-up) | 35 |

Every non-starter code cell is followed by a walkthrough Markdown cell (programmatic check: 0 exceptions). Provenance spot-check against `dl` pages 406–423 confirms the cited but prose-only items: 12-step training loop (p. 409), Listing 9-8 `betas=(0.5, 0.999)` (p. 413), Listing 9-9 `retain_graph=True` and `ones_like` (p. 414), Figure 9-5 oscillation (p. 418), “about 0.5” equilibrium wording (p. 419), exercises 9-1/9-2 on learning rates and `features_dim` (p. 419), label-embedding-as-second-channel discriminator (p. 421), and “the networks will learn more quickly” for conditional training (p. 423). These are advisory citations, all accurate.

## Blocking fixes

None.

## Advisories (non-blocking)

1. **Forward link**: cell 110 links `m08_02_diffusion.ipynb`, which does not exist yet (`m08_02_diffusion` is queued). Same convention as other modules’ forward links.
2. **Code-cell length**: eight cells exceed the 25-line target (cells 1=35, 27=26, 34=30, 49=37, 52=37, 58=28, 86=29, 96=35) though none reaches the 40-line ceiling, and each has a walkthrough. Cell 52/96 are the two training functions, where the length buys one-idea-per-line readability.
3. **Feature table coverage**: cell 0’s “New PyTorch features unlocked here” lists `nn.BCEWithLogitsLoss`, `torch.logit`, `nn.Embedding` but not `nn.Unflatten`, `torch.pdist`, `torch.cosine_similarity` (used at cells 34, 62, 101). `Unflatten` is explained in cell 33 prose immediately before the generator cell but has no toy cell of its own.
4. **Watch-out without a demo cell**: cell 94’s `image_size`/label-map coupling is asserted, not executed on the page; it reproduces when re-run (`Sizes of tensors must match … Expected size 16 but got size 8`).
5. **Starter cells** carry `execution_count` values (comment-only, no output) — allowed by `nb_tool`, though a strict “empty, unexecuted starter” reading would prefer them clean. QA’s own `execute` necessarily assigns those counts.
6. **Loose prose characterisations** (numbers themselves match): cell 99 “well above the coin-flip value … at times” (only epoch 5 = `0.7762` is above `0.6931`; five rows are below); cell 110 “narrowing … to a single digit taking `0.94`” (epoch 30 has 3 distinct digits with largest share `0.94`).
7. **Internal rationale tension**: cell 2 awards the conditional GAN 30 epochs because “adding the label makes the generator’s job harder”, while cell 95 notes the book’s position that conditional training learns *more quickly* and over-long training risks mode collapse. Not a factual error — the measured run stays balanced — but the two rationales could be reconciled.
8. **`FAST_DEMO=False` fidelity**: the `else:` branch keeps the `16 × 16` canvas (documented at cells 2 and 26) rather than the book’s `64 × 64`; sizes, latents and epochs do change. Deliberate and off-budget by design (`requires_fast_demo: false`), verified executable end-to-end.
9. **Scratch hygiene**: `artifacts/tmp/` contains only another task’s leftovers (`m06_02_qa/`), outside this task’s ownership; QA’s own scratch directory was deleted.

## VERDICT: PASS

10/10 rubric points pass. The three executed-output contradictions and the measured misstatement that caused the previous FAIL (cells 68, 97, 104, 106) are fixed and re-verified against freshly executed stdout; no new contradiction was introduced. The notebook executes top-to-bottom on CPU in 25.5 s with zero tracebacks, teaches all four required lessons at depth (2.6k–4.8k Markdown words each, 6–12 non-starter code cells each), gives every `owned_gap_apis` item a just-in-time toy lesson, reproduces every quoted number (132 quoted lines verbatim, 30 cross-checked numeric claims, all four solution cells), measures mode collapse and conditional control with real instruments rather than eyeballing, is original prose (2 unavoidable shingles vs the PDF slice), stays offline and inside its ownership boundary, and its faithful `else:` branch runs end-to-end (41/41 cells, 0 errors, 180.1 s scratch run).

Transition: `in_review` → **`ready_to_integrate`** with this report attached, `verified_cmd "qa execute+validate+stats+rubric+repro"`, duration 25.5 s.
