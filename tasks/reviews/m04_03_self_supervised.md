# QA Review — `m04_03_self_supervised`

**Task:** M4.3 Self-Supervised Representation Learning (`dl` PDF pages 282–308, printed 252–278)
**Notebook:** `04_representation/m04_03_self_supervised.ipynb`
**QA agent:** `qa-wf17-m04_03_self_supervised` (fresh — `author_history[-1] = author-wf17-m04_03_self_supervised`)
**Attempt:** 2 of 2 (re-review after the `qa-wf16` FAIL; author `wf17` fixed three cell-indexed defects)
**Promoted module / test:** none (`promoted_module: null`, `test_file: null`; `INTERFACES.md` states M1–M5 promote nothing)
**Verified command:** `qa execute+validate+rubric`
**Measured runtime:** **13.8 s** (nb_tool reported, `device=cpu`, `timeout/cell=60 s`; QA wall clock 15.07 s)
**Verdict:** **PASS — 10/10**

---

## 1. Mechanical checks

| # | Command | Result |
| ---: | :--- | :--- |
| 1 | `uv run python scripts/task_ctl.py claim --role qa --agent qa-wf17-m04_03_self_supervised --task-id m04_03_self_supervised --json` | **claimed** → `in_review` at `2026-12-12T21:14:56Z` |
| 2 | `uv run python scripts/nb_tool.py execute 04_representation/m04_03_self_supervised.ipynb --device cpu --timeout 60` | **EXECUTED in 13.8 s**, `device=cpu`, 0 tracebacks, 25/25 code cells executed |
| 3 | `uv run python scripts/nb_tool.py validate … --require-executed` | `PASS … (kernel=llm-reasoning-lab, code=25, cells=61)` |
| 4 | `uv run python scripts/nb_tool.py stats … --json` | see §2 |
| 5 | `uv run python scripts/nb_tool.py read-outputs … --max-chars 4000` | 25 code-cell outputs captured and cross-checked in §4 |
| 6 | Independent replay: all 25 code cells re-executed in one fresh namespace, then the 3 `<details>` solutions | **all 23 non-starter cells re-ran bit-identically**; **3/3 solutions reproduce verbatim** |
| 7 | Targeted re-run of every gotcha that asserts behaviour | **11/11 reproduce** (including the formerly-failing cell 10) |
| 8 | `ruff` / `pytest` | **N/A** — `promoted_module` and `test_file` are `null` |

## 2. Measured runtime and `stats` snapshot

```text
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\04_representation\m04_03_self_supervised.ipynb
         in 13.8s (device=cpu, timeout/cell=60s)
```

```json
{
  "total_cells": 61,
  "markdown_cells": 36,
  "code_cells": 25,
  "markdown_words": 9816,
  "avg_words_nontrivial_markdown": 272.7,
  "details_blocks": 3,
  "starter_code_cells": 3,
  "executed_code_cells": 25,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "04_representation\\m04_03_self_supervised.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

Depth floors (3 required lessons): 9816 markdown words (floor 1200), 272.7 avg words per non-trivial markdown cell (floor 120), 6/7/9 code cells in lessons 4.9/4.10/4.11 (floor 2 cycles), 5 ASCII flow diagrams (floor 3), 11 `> **Watch out:**` callouts (floor 3), 3 `<details>` solutions and exactly 3 starter cells = 1 per lesson, 0 stub markers.

## 3. Ten-point rubric

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :---: | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate` PASS; `stats.kernel = llm-reasoning-lab`; 61 cells / 36 md / 25 code |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s | **PASS** | executed in **13.8 s**; `tracebacks: 0`; `executed_code_cells: 25`; no error outputs |
| 3 | All `required_lessons` present, incremental depth, no rushed tail, no stubs, no undigested >40-line wall | **PASS** | lessons at cells **3** (`## 4.9 Self-supervised learning without labels`), **20** (`## 4.10 Pretext tasks and representation quality`), **38** (`## 4.11 Localizing particles with LodeSTAR-style training`); 2641/2973/3423 md words; 6/7/9 code cells; `stub_markers: []`. Cell **28** is 43 lines, but cell **29** now carries the explicit in-walkthrough justification (see fix F3); cell **1** is exactly 40 lines and cell **2** justifies it |
| 4 | Every `owned_gap_api` has a toy JIT micro-lesson before production use; every `referenced_gap_api` has reminder + working link | **PASS** | **contrastive loss**: cells **8** (why/`sim` snippet) → **9** (toy `(8, 2)` views, masked vs unmasked loss) → **10** (walkthrough), all before the production `nt_xent` in cell **11**. **pretext task**: cells **21** (paragraph) → **22** (toy 4-glyph `torch.rot90`, 5 lines) → **23**, before `rotation_dataset` in cell **26**. **`nn.Conv2d`** and **`DataLoader`**: reminder + resolving links in cells **0** and **3** |
| 5 | Every non-starter code cell is followed by an accurate walkthrough; every claim about executed behaviour/output matches stdout and reproduces, with a concrete gotcha | **PASS** | 22/22 non-starter code cells have a following walkthrough; 23 verified numbers match stdout (§4); 3/3 solutions reproduce; 11/11 gotchas re-run. **The three wf16 blocking defects are fixed and re-verified**: cell **10** (§5.1), cell **30** step 3 (§5.2), cell **32** (§5.3) |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` | **PASS** | 4.9: cells **17** (`### Key takeaway` + `### Try it yourself`) / **18** (`# Your code here`) / **19** (`<details>`); 4.10: **35/36/37**; 4.11: **57/58/59**. `details_blocks: 3`, starter cells exactly `[18, 36, 58]` |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | spot-checked `dl` pp. 282–286 and 295–297: no verbatim sentence, caption, exercise, or listing comment reused; 5 fenced flow diagrams at cells **3** (contrastive pipeline), **20** ×2 (probe vs pretext, jigsaw quadrants), **38** ×2 (consensus flow, centre-of-mass head). `$`/`$$` delimiters balanced in all 36 markdown cells (0 unbalanced), no `\text{}`, no URLs, no gated resources |
| 8 | `get_artifacts_dir()` I/O, `get_device()`, `FAST_DEMO = True` with a faithful `else:` | **PASS** | cell **1**: `set_seed(123)`, `DEVICE = get_device()`, prints `torch:`/`device:`, `FAST_DEMO = True` + complete `else:` branch. `else` arithmetic is faithful and consistent: glyph head `16*(64//4)**2 = 4096`, particle `51//8 = 6` cells → dense head `32*6*6 = 1152`, centre-of-mass centres `3.5 … 43.5` inside 51, `n_transforms = 8` and `max_epochs = 100` match the book (pp. 285–289, 297). Writes only under `get_artifacts_dir("fixtures/m04_03")` (cells **4**, **39**). 0 hits for network imports, absolute paths, `os.chdir`, `sys.path`, `.cuda()`, bare `except:` |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, inline equality | **PASS** (N/A module) | `promoted_module`/`test_file` are `null`; `INTERFACES.md`: "Fundamental notebooks (M1-M5, M8, M11) … promote nothing"; no `src/**` or `tests/**` file references `m04_03`/`self_supervised`/`LodeSTAR`. Only `04_representation/m04_03_self_supervised.ipynb` is attributable to this task's author window (see §6) |
| 10 | `./books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/*.pdf` mtimes 2026-12-11 13:42 / 2026-12-12 07:43 UTC — all predate both author windows; `AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `pyproject.toml`, `uv.lock`, `scripts/`, `src/from_scratch_lib/common.py`, `tests/test_common.py` carry no author-window write; `artifacts/tmp/` contained **no `m04_03_self_supervised/` scratch** at audit time; `tasks/requests/` empty |

## 4. Quoted-number cross-check (≥8 required; 23 checked)

Numbers below are from `read-outputs` after the QA `execute`, and were independently re-derived by replaying all 23 non-starter code cells in a fresh namespace — every value reproduced bit-identically.

| # | Prose cell | Quoted in Markdown | Executed stdout / recomputation | Match |
| ---: | :--- | :--- | :--- | :---: |
| 1 | 2 | `torch: 2.15.0+cpu`, `device: cpu`, glyph `36 / 12`, epochs `8 / 6 / 80`, particles `64 / 64`, `100` steps, `5.0 px`, `8` transforms | identical (cell 1) | ✅ |
| 2 | 5 | `(144, 1, 12, 12)`, `(144,)`, `[36, 36, 36, 36]`, `(48, 1, 12, 12)`, keys `images, labels` | identical (cell 4) | ✅ |
| 3 | 7 | `(32, 1, 12, 12)` twice, `1.5045`, `0.0`, `-0.371 to 1.381` | identical (cell 6) | ✅ |
| 4 | 10 | `(8, 2)`, `(8, 8)`, `0.9711`, `-0.7108`, `5.0`, `0.0547`, `0.795856`, `True` | identical (cell 9); diagonal logits all exactly `5.0`, `1/τ = 5.0` | ✅ |
| 5 | 12 | `(32, 1, 12, 12) -> (32, 16)`, `3568`, `4.0485`, `4.143` | identical (cell 11); `80+1168+2320 = 3568`, `ln 63 = 4.1431` | ✅ |
| 6 | 12 | "`flatten(1)` … $16 \times 3 \times 3 = 144$" | 12→6→3 after two pools; head in_features 144 | ✅ |
| 7 | 14 | `[3.7832, 3.238, 2.8196, 2.8604, 2.7354, 2.6669, 2.7199, 2.6677]`, `3.7832 -> 2.6677` | identical (cell 13); drop `1.1155`; `5 batches/epoch × 8 = 40` steps | ✅ |
| 8 | 16 | `(144, 16)`, `1.2537`, `0.8303 -> 0.00448658`, `2.296e-05` | identical (cell 15); ratio `185.1` ≈ "nearly two hundred" | ✅ |
| 9 | 19 | `fresh encoder mean pairwise distance: 0.3405` | **re-executed solution → `0.3405`** | ✅ |
| 10 | 23 | `(4, 1, 12, 12)`, `(4, 4, 1, 12, 12)`, `[0, 1, 2, 3]`, `[0.25, 0.25, 0.25, 0.25]` | identical (cell 22) | ✅ |
| 11 | 25 | `[0.0, 0.0, 1.0, 0.0]` ("three of the four … exactly `0.0`") | identical (cell 24), exactly three zeros | ✅ |
| 12 | 27 | `[1.3896 … 1.3644]`, accuracy `0.319`, `ln 4 = 1.386`, movement `0.0252`, excess `0.069` | identical (cell 26); `1.3896-1.3644 = 0.0252`, `0.319-0.250 = 0.069` | ✅ |
| 13 | 27 | "expands the 144 training glyphs into four views each, 576 examples" | `len(rotation_loader.dataset) = 576` | ✅ |
| 14 | 29 | `[1.3675 … 0.8596]`, accuracy `0.595`, movement `0.5079`, "twenty times" | identical (cell 28); `0.5079/0.0252 = 20.15`; `len(jigsaw_loader.dataset) = 576` | ✅ |
| 15 | 34 | 4-row probe table, `one test glyph = 0.0208`, random gain `0.125` | identical (cell 33); `1/48 = 0.0208`; `0.958-0.833 = 0.125` | ✅ |
| 16 | 37 | `budget 2 … 0.792`, `budget 4 … 0.917` | **re-executed solution → `0.792` / `0.917`** | ✅ |
| 17 | 40 | `(64, 1, 64, 64)` twice, `[[35.93, 32.59], [36.16, 33.05], [35.42, 27.04]]`, peak `(32, 36)`, keys `images, positions` | identical (cell 39) | ✅ |
| 18 | 42 | first title reads `(35.9, 32.6)` | `:.1f` of `[35.93, 32.59]` → `(35.9, 32.6)` | ✅ |
| 19 | 44 | `(32, 36) → (29, 41)` for `(+5 x, -3 y)`, `(37, 33)` for swapped order | identical (cell 43); col +5, row −3; swap = col −3, row +5 | ✅ |
| 20 | 48 | `[2.173, 0.42, 0.314, 0.168, 0.142]`, `2.173 -> 0.209`; "0.142 at step eighty", "final, hundredth step … 0.209" | identical (cell 47); `dense_losses[80] = 0.142`, `dense_losses[99] = 0.209`, 100 steps | ✅ |
| 21 | 50 | `4.43`, `44.914`, bias `[-32.037, -31.476]`, `0.626`, bias `[0.158, 0.141]`, std `[3.445, 3.911]` / `[2.99, 3.554]`, "about one seventh", `u ↦ 63-u` | identical (cell 49); `4.43/0.626 = 7.08`; `PARTICLE_SIDE-1 = 63` | ✅ |
| 22 | 52 | "cells `[3.5, 11.5, 19.5]`", "cell j covers `8j…8j+7`, centre `8j+3.5`", 64 cells | buffer `(1,1,8,8)` = 64 cells; first three `3.5, 11.5, 19.5`; last `59.5` | ✅ |
| 23 | 54, 56, 59 | `[2.415 … 0.116]`, `2.415 -> 0.087`; `0.567`, bias `[-0.534, 0.077]`; sums `1.0 1.0`; `0.163` | identical (cells 53/55); **re-executed solution → `0.163`** | ✅ |

## 5. Verification of the three wf16 blocking fixes (all resolved)

**5.1 Cell 10 — gotcha replaced with a demonstrated claim (was blocking #1).**
The old sentence about `-inf` being "buried under the scaling" is gone. The new `> **Watch out:**` asserts: the self logit is pinned at `5.0`; a cosine can never exceed `1.0` so a positive pair can never beat `5.0`; leaving the diagonal in gives `0.795856` instead of `0.0547` on the same matrix. Re-run on the cell-9 tensors:

```text
diagonal logits:                     [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]
1.0 / TEMPERATURE:                   5.0                # hard ceiling for a cosine
largest off-diagonal logit:          5.0                # a tie at most, never a win
masked loss / unmasked loss:         0.054725 / 0.795856
row-argmax == diagonal (all rows):   True
```

Every clause now matches executed behaviour, and the claim is bounded to what cells 9–10 print. **Requirement met.**

**5.2 Cell 30 step 3 — probe standardisation now described correctly (was blocking #2a).**
New text: statistics come from "all 144 training images — the full split, labelled or not", and "the standardisation statistics are not restricted to that subset". This matches cell 31 (`train_feats.mean(dim=0)` over `encoder(glyph_train_x)`). Re-measured: at `budget = 4` (16 labelled rows) the all-144 and labelled-subset statistics differ by `max |Δmean| = 0.0213` and `max |Δstd| = 0.0130`, so the distinction the walkthrough now draws is exactly the executed one. **Requirement met.**

**5.3 Cell 32 — "without retraining the encoder" (was blocking #2b).**
New text states each call repeats the encoder's forward pass over the 144 training and 48 test images but "never retrains the encoder", at a cost of "two gradient-free forwards and 80 steps on a 4-wide head". Verified: `encoder(glyph_train_x …)` and `encoder(glyph_test_x …)` each appear once in `linear_probe`; the optimiser receives `head.parameters()` only; after a probe call every encoder weight is bit-identical and the encoder is left in `eval()`; `PROBE_STEPS = 80`, 4 classes. **Requirement met.**

The three advisories from the wf16 review were also addressed: cell 28's 43-line length is now explicitly justified in cell 29; cell 2 now separates "the book's particle budget" from "a much larger course-scale glyph budget"; cell 40 now states that `particles.pt` holds the **test** split only.

## 6. Gap APIs, anatomy, links, offline, device, ownership, scratch

- **Contrastive loss (owned gap API):** cells 8→9→10 give a genuine JIT micro-lesson on a toy `(8, 2)` embedding (four seeded points, two noisy views each, masked vs unmasked loss, diagonal-vs-positive logit) *before* `nt_xent` and the real encoder in cells 11/13.
- **Pretext task (owned gap API):** cells 21→22→23 give a toy four-glyph rotation task (`(4, 4, 1, 12, 12)`, mean pixel per rotation) *before* `rotation_dataset`/`jigsaw_dataset` in cells 26/28.
- **Referenced gap APIs:** `nn.Conv2d` and `DataLoader` each get a one-sentence reminder plus a resolving relative link in cells 0 and 3. All **6 distinct relative `.ipynb` links** in the notebook resolve on disk: `../03_vision/m03_01_convolutions.ipynb`, `../part0_pytorch_foundations/06_data_loaders.ipynb`, `m04_01_autoencoders_vaes.ipynb`, `../01_learning/m01_02_mlp_multiclass.ipynb`, `../02_training/m02_01_optimizers.ipynb`, `../05_sequences/m05_01_rnn_sequences.ipynb`.
- **Anatomy:** cell 0 header (title/module/source/topic/printed+PDF pages/hook/prerequisites/3 lesson list/5-row API table/previously-learned table); cell 1 setup; per-lesson Markdown→Code→Markdown cycles; Key Takeaway → Try it yourself → `# Your code here` → `<details>`; wrap-up at cell 60 with the next-notebook link. No promoted-module check needed.
- **Offline:** 0 hits for `requests|urllib|http|socket|huggingface|hf_hub|wget|curl|download`; no bare URLs in markdown; both fixtures synthesised under `get_artifacts_dir("fixtures/m04_03")` with plausible keys (`images`/`labels`, `images`/`positions`) and seeded generators (`default_rng(123)`, `default_rng(321)`). The cell-5 claim that re-running rewrites **byte-identical** tensors was re-measured: `sha256` identical before/after (`da8656cf…53eb`, 85 853 bytes both times).
- **Determinism:** `set_seed(123)` in cell 1; every later `torch.rand*` is either behind a seeded `torch.Generator` or preceded by `torch.manual_seed` (cells 9, 15, 47, 53); `DataLoader` shuffles use explicit seeded generators (cells 6, 26, 28).
- **Device:** `get_device()` → `cpu`; all tensor motion uses `.to(DEVICE)`; no hardcoded `.cuda()`.
- **Ownership:** within this task's author window (21:08:48–21:12:10 UTC) the only file attributable to `author-wf17-m04_03_self_supervised` is the notebook itself. A repo-wide mtime scan also shows `src/from_scratch_lib/book1/attention.py` at 21:09:40 — that file is the **promoted module of `m06_01_self_attention`, owned by `author-wf17-m06_01_self_attention`**, whose claim (21:08:46 → 21:14:32) runs concurrently and whose `owned_files` list it. It is **not** an m04_03 write and not an ownership violation by this task. No `src/`, `tests/`, `scripts/`, `PROGRESS.md`, `INTERFACES.md`, `pyproject.toml`, or `__init__.py` write is attributable to this task.
- **Scratch:** no `artifacts/tmp/m04_03_self_supervised/` directory exists at any point of this review (`artifacts/tmp/` itself is shared scratch for concurrent tasks: at audit time it held only another task's `m09_02_dqn/`, never an m04_03 entry); `tasks/requests/` is empty; only `artifacts/fixtures/m04_03/{glyphs.pt, particles.pt}` exist (gitignored artifacts area, regenerated by QA `execute`).

## 7. Book fidelity and originality spot-check

- **pp. 282–284** (contrastive / non-contrastive / geometric): the notebook teaches the same positive/negative-pair construction and the same "augmentation defines the invariance" argument. Cell 16's collapse warning paraphrases the book's online/target-network + predictor asymmetry correctly ("pairs an online network with a slowly moving target network and adds a predictor … so the trivial constant solution stops being a fixed point"). Wording, glyph corpus, `nt_xent` derivation, ASCII diagrams, and exercises are freshly written; the book's "attract/repel" phrasing, figure captions, and listing comments are not reused.
- **pp. 285–289** (particle fixture, translation, detransformation): the `else:` branch reproduces the book's budget exactly — `image_size = 51`, 100 training frames, 5,000 test frames, `n_transforms = 8`, `max_epochs = 100` (p. 297 `dl.Trainer(max_epochs=100)`). The notebook's `translate_batch` sign convention `(dx, dy) = (x, y)`, its `(8, 8, 2)` consensus grouping, and the `u ↦ 63 - u` un-reflection map `0.5*(direct + (63 - flipped))` are algebraically the book's `½(y_direct − y_flipped) + image_size/2 − 0.5` for a 64-pixel frame (image_size/2 − 0.5 = 31.5) — correct and independently derived.
- **pp. 295–297** (LodeSTAR): cell 52's formula is character-for-character the book's **equation 6.2**, `r = Σᵢ(rᵢ + Δrᵢ)ρᵢ / Σᵢρᵢ`, so its claim "This is the book's equation 6.2 written out" is true; the three-channel (ρ, Δy, Δx) construction and the "no offset correction needed" conclusion match p. 296–297.
- No sentence, figure caption, listing comment, exercise, or analogical wording from the PDFs is reproduced.

## 8. Advisories (non-blocking; rubric 5 scope — provenance/units/cosmetics)

1. **Cell 1 (`else:` comment) mixes units for the book's particle budget.** "…5,000 test particles, 100 training epochs and 8 transformations per step" cites `max_epochs = 100` (verified on p. 297), but the `else:` branch expresses that budget as `LOCALIZER_STEPS = 1_500` optimiser steps, not 100 epochs. Optional rewording: "…1,500 optimiser steps (the book trains LodeSTAR for 100 epochs)".
2. **STYLE_GUIDE §7 asks the gap-API toy cells to print shape/dtype; cells 9 and 22 print shapes (and values) but not dtype.** Cosmetic; the micro-lessons are otherwise compliant.
3. **Cell 44:** "this is the first place in the course where a tensor axis and a physical axis disagree" is a course-wide provenance claim that this notebook cannot substantiate. The behavioural part of the gotcha (`(5, -3)` vs `(-3, 5)` → opposite corners) does reproduce.
4. **Cell 48 has no `> **Watch out:**` callout** (every other walkthrough has one). The lesson-level floor is satisfied (11 callouts total), so this is style-only.

---

## VERDICT

**VERDICT: PASS — 10/10.**

Rubrics 1–10 all pass. The notebook executes top-to-bottom on CPU in **13.8 s** with zero tracebacks; all 23 quoted numbers, the 3 `<details>` solutions (`0.3405`, `0.792`/`0.917`, `0.163`) and all 11 gotchas reproduce bit-identically from a fresh independent replay. The three blocking defects from the `wf16` review are fixed exactly as required (cell 10 gotcha now demonstrated by cells 9–10; cell 30 step 3 now describes the all-144 standardisation; cell 32 now says "without retraining the encoder"), and the earlier advisories (cell-28 length justification, cell-2 provenance split, cell-40 fixture clarification) were also addressed.

**Blocking fixes: none.** Advisories in §8 are optional and do not require re-review. Transitioning to `ready_to_integrate`.

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 04_representation\m04_03_self_supervised.ipynb (kernel=llm-reasoning-lab, code=25, cells=61)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 25/25 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 and 3 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 10/10 relative links resolve |
| Rewritten link labels | **PASS** — `06_data_loaders` -> **1.8 Training an MLP on handwritten digits** (3 links); heading verified verbatim |
| Referenced gap APIs | **PASS** — `DataLoader` (owner `m01_02_mlp_multiclass`, §1.8) has a reminder + resolving owner link; non-M0 `nn.Conv2d` (owner `m03_01_convolutions`) link preserved |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 and 3 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

