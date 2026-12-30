# QA Review — `m03_01_convolutions` (M3.1 Convolutions and Feature Maps) — 2nd QA pass

- **Task:** `m03_01_convolutions` · module M3 · book `dl` · PDF pages 126–139 (printed 96–109)
- **Notebook:** `03_vision/m03_01_convolutions.ipynb` (52 cells: 33 Markdown, 19 code; kernel `llm-reasoning-lab`)
- **Author history:** `author-wf7-m03_01_convolutions` (→ review 11:46:14Z) · `author-wf8-m03_01_convolutions` (fix pass → review 12:19:56Z)
- **QA reviewer:** `qa-wf8-m03_01_convolutions` — independent: `author_history[-1] != qa_agent`; claim 2026-12-12T12:39:51Z
- **Prior QA verdict (qa-wf7, report replaced by this file):** FAIL 9/10 on rubric 5, one defect: cell 7 mislabelled the window slices of cell 6.
- **Scope:** all 10 rubric points; every gotcha/behavioural claim re-executed; every count/index/width claim re-measured; 34-entry claim ledger cross-checked against executed stdout; PDF slice (14 pages) re-read for fidelity and originality; links, device/seed, artifact I/O, ownership, duplicate Markdown, scratch hygiene audited.
- **Owned write scopes used:** refreshed notebook outputs (`nb_tool.py execute`, ×3) + this report. **No** notebook prose/code edit, no `src/`/`tests/`/`books/`/governance edit, no git.

---

## 1. Measured runtime

| Run | Command | Result | Duration |
| :--- | :--- | :--- | ---: |
| Execution 1 (primary) | `uv run python scripts/nb_tool.py execute 03_vision/m03_01_convolutions.ipynb --device cpu --timeout 60` | `EXECUTED … in 7.2s`, 0 tracebacks | **7.2 s** (wall clock 8.49 s) |
| Execution 2 (determinism) | same | `EXECUTED … in 6.4s` | 6.4 s (wall 7.45 s) |
| Execution 3 (output diff) | same | `EXECUTED … in 6.2s` | 6.2 s |

Budget: **7.2 s ≪ 60 s**. `requires_fast_demo` is `false` for this task, but the fast path is the default and the floor is still met. `device: cpu` printed by cell 1; `LLM_LAB_DEVICE=cpu` honoured.

**Determinism:** automatic comparison of all cell outputs across runs 2 and 3 is identical in text and figures (min/max `-1.5611 / 1.6706`, all shapes, all values). The only difference is an nbclient *stream-chunk boundary*: cell 42's stdout arrived as one stream in run 3 and as two concatenated streams in run 2 (`first conv output:` / ` (1, 8, 10, 14)`); concatenated text is byte-identical. Not an output-content change.

## 2. `stats --json` snapshot (after final execution)

```json
{
  "total_cells": 52,
  "markdown_cells": 33,
  "code_cells": 19,
  "markdown_words": 8588,
  "avg_words_nontrivial_markdown": 260.2,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 19,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "03_vision\\m03_01_convolutions.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

`validate --require-executed` → `PASS 03_vision\m03_01_convolutions.ipynb (kernel=llm-reasoning-lab, code=19, cells=52)`.
NB metadata: `nbformat 4 / minor 5`, `kernelspec.name = llm-reasoning-lab`, `language_info.name = python`, execution counts `1…19` sequential, 0 error outputs, 0 Markdown cells carrying outputs.

Depth floors for 4 lessons (STYLE §5): words 8588 ≥ 1600 ✓ · Markdown per lesson 1388 / 1795 / 2200 / 1980 ✓ · code cells per lesson 3 / 4 / 5 / 6 (cycles 2 / 3 / 4 / 5) ✓ · ASCII diagrams 4 (cells 3, 11, 23, 37) ✓ · `> **Watch out:**` 1 / 1 / 2 / 1 ✓ · `<details>` 5 (4 lessons + wrap-up exercises) ✓ · starter cells exactly 4, one per lesson ✓ · longest code cell 22 lines total / 20 non-blank ≪ 40 ceiling ✓ · stub markers none ✓.

## 3. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | nbformat 4.5; `kernelspec.name = llm-reasoning-lab`; `language_info.name = python`; JSON parses cleanly; `validate --require-executed` PASS (52 cells, 19 code); execution counts contiguous 1–19; no Markdown cell owns outputs. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | 3 executions, all exit 0; `tracebacks: 0`, `executed_code_cells: 19`; 7.2 / 6.4 / 6.2 s. The only exceptions are deliberate and caught by design: cell 29 (`RuntimeError` on 1-channel RGB input) and cell 46 (two `RuntimeError`s) are caught with `except RuntimeError` and printed as one-line stdout messages — 0 error outputs in the file. Deterministic across runs (§1). |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stub markers, no >40-line code wall | **PASS** | `## 3.1` cell 3 · `## 3.2` cell 11 · `## 3.3` cell 23 · `## 3.4` cell 37 (titles match the manifest verbatim). Tail lesson 3.4 = 6 code cells (38, 40, 42, 44, 46) + 1980 words + figure + classifier + 2 caught shape failures + wrap-up exercise: not rushed. `stub_markers: []`; longest code cells 22/20/15/15 lines. |
| 4 | Every `owned_gap_apis` has a toy-tensor JIT micro-lesson before production use; every `referenced_gap_apis` has a reminder + working link | **PASS** | `F.conv2d`: JIT 12 → toy code 13 (prints shape/dtype) → walkthrough 14 → first production use 13; `stride`/`padding`: JIT 15 → toy code 16 → walkthrough 17; `nn.Conv2d`: JIT 24 → toy 25 → walkthrough 26 → first layer use 25; `nn.MaxPool2d`: JIT 31 → toy 32 → walkthrough 33. No owned API is first used inside a large model cell. Referenced: `nn.Module` reminder cell 0 ("every layer and block on this page is an `nn.Module`") + link `../part0_pytorch_foundations/05_neural_networks.ipynb` (18 occurrences of `nn.Module` there) and reminder cell 37; `torch.randn` reminder cell 0 + link `../part0_pytorch_foundations/02_tensors.ipynb` (5 occurrences there) + reminder cell 12. All four gap-API link targets resolve on disk. |
| 5 | Every non-starter code cell followed by an accurate line-by-line walkthrough, cited shapes/numbers matching stdout, with a concrete gotcha | **PASS** | Code→walkthrough pairs: 1→2, 4→5, 6→7, 13→14, 16→17, 18→19, 25→26, 27→28, 29→30, 32→33, 38→39, 40→41, 42→43, 44→45, 46→47 — all 15 present, quote their stdout verbatim and explain each non-trivial line. Gotchas: cell 5 (forgotten `+1` → 7 vs 8 windows), 19 (stride-2 silently drops last row: edit → `False`), 30 (channel-count `RuntimeError`, text reproduced), 33 (5×5 pool → `(1,1,2,2)`, `20.0` discarded), 47 (two `addmm` errors, texts reproduced). **The prior FAIL is fixed**: cell 7 now states index 2 = `step[2:5]` = `[0,0,1]` → 1.0, index 3 = `step[3:6]` = `[0,1,1]` → 1.0, index 4 = `step[4:7]` = `[1,1,1]` → 0.0 — each re-measured and reproducing (§4). |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | 3.1: cells 8 (takeaway + Try it) / 9 (starter stub, no outputs) / 10 (`<details>`, solutions run to `windows: 7`, `smoothed: [0,0,0,0.5,1,1,1]`); 3.2: 20/21/22 (`(1,1,4,4)`, `check … = 4`); 3.3: 34/35/36 (`150`, `(1,2,6,6)`); 3.4: 48/49/50 (`(1,4)`, `468`, `468`). `details_blocks: 5`, `starter_code_cells: 4`; wrap-up cell 51 adds a 5th `<details>` with 2 exercises + expected outputs. |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | PDF slice vs 8588 notebook Markdown words: **0** shared 8-grams containing ≥3 English stopwords; 16 shared 8-grams total, all numeric fixture sequences (`0 2 0 2 0 2 0 2`, `1 1 1 1 1 1 1 1`) or `nn.Sequential` API tokens from Listing 3-7/3-8; longest shared contiguous run = 16 tokens of API names. 4 ASCII diagrams (cells 3, 11, 23, 37) each on a shape/flow change. LaTeX: 2 display blocks (cells 11, 23), 24 inline pairs; `$$` and `$` counts even, `\left`/`\right` paired 1:1, brace counts balanced 4:4 and 7:7. No hype words, no absolute paths, no URLs. |
| 8 | Artifact I/O via `get_artifacts_dir()`; device via `get_device()`; `FAST_DEMO = True` and faithful `else:` both valid | **PASS** | Cell 1: `set_seed(123)`, `DEVICE = get_device()`, prints `torch: 2.15.0+cpu` / `device: cpu`; `FAST_DEMO = True` at top with a complete `else:` branch (16 / 32 filters = Listing 3-7). No file I/O anywhere (`open(`, `Path(`, `torch.save`, `savefig`, `get_artifacts_dir` all absent) — the checkerboard is synthesised in memory, so the artifact clause is vacuously satisfied and the page is fully offline (no network imports/calls). `else:` branch emulated: base → `(1, 32, 1, 2)`, `base(image)` → `(32, 1, 2)` (the book's `torch.Size([32, 1, 2])`), head `Linear(64, 2)` → `(1, 2)` — semantically faithful. |
| 9 | Strict file ownership; promoted module/test (if any) match `INTERFACES.md`, pass ruff + pytest, and match the inline implementation | **PASS (N/A module)** | `promoted_module: null`, `test_file: null` → no module/test required; `INTERFACES.md` has no M3 entry (only its general "M1-M5 … promote nothing" line); `src/from_scratch_lib/` contains only `common`, `book1/{data,tokenizer}`, `book2/verifier`; `tests/` has no M3 test. Wrap-up cell 51 correctly has **no** module-vs-inline check (none exists to check); ruff/pytest not applicable. Author `owned_files` = `["03_vision/m03_01_convolutions.ipynb"]`; no other task file touched (§6). |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/*.pdf` mtimes 2026-12-11 19:12:21 / 19:12:22 and 2026-12-12 13:13:14 — all older than the author claim (12:17:41Z = 17:47:41 local). `AGENTS.md` 13:22, `STYLE_GUIDE.md` 16:34, `INTERFACES.md` 13:23, `CURRICULUM.md` 13:21, `pyproject.toml`/`uv.lock` 13:22, `scripts/*` ≤13:34, `src/from_scratch_lib/common.py` and `tests/test_common.py` 2026-12-11 19:25 — all predate the author window. `artifacts/tmp/m03_01_convolutions/` **does not exist**; `artifacts/tmp/` is empty. The notebook's mtime (18:17) is this QA execution's refreshed output, inside QA's write scope. |

**Score: 10/10 PASS.**

## 4. Re-verification of the prior FAIL (cell 7 — walkthrough of cell 6)

Rebuilt independently (`set_seed(123)`, same tensors, same loop):

| Index | Measured window | Content | Response | Cell-7 text today |
| ---: | :--- | :--- | ---: | :--- |
| 0 | `step[0:3]` | `[0.0, 0.0, 0.0]` | 0.0 | listed as flat ✓ |
| 1 | `step[1:4]` | `[0.0, 0.0, 0.0]` | 0.0 | listed as flat ✓ (old text wrongly claimed `[0,0,1]` → 1.0) |
| 2 | `step[2:5]` | `[0.0, 0.0, 1.0]` | 1.0 | "index `2` covers `step[2:5]` = `[0, 0, 1]` … = 1.0" ✓ |
| 3 | `step[3:6]` | `[0.0, 1.0, 1.0]` | 1.0 | "index `3` covers `step[3:6]` = `[0, 1, 1]` … = 1.0" ✓ |
| 4 | `step[4:7]` | `[1.0, 1.0, 1.0]` | 0.0 | "index `4` covers `step[4:7]` = `[1, 1, 1]` … = 0" ✓ |
| 5 | `step[5:8]` | `[1.0, 1.0, 1.0]` | 0.0 | listed as flat ✓ |

`responded = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]`, `peak index: 2`, four zeros of six, spike two samples wide — every statement in cell 7 now matches measurement. **Fixed.**

## 5. Claim ledger — gotchas, behavioural claims, and every count/index/width claim

All values below were recomputed from the cell source with `set_seed(123)` and compared to the executed stdout in the notebook (`read-outputs`).

| Cell | Claim | Independent measurement | Verdict |
| ---: | :--- | :--- | :--- |
| 2 | 3×4 squares; 192 weights per dense unit; 256×256 → 65,536 | `12//4=3`, `16//4=4`, `12*16=192`, `256*256=65536` | ✓ |
| 3 | window 1 `[0 2]` → 1.0; window 2 `[2 0]` → 1.0; 8 windows; `9−2+1=8` | `signal[0:2]=[0,2]`, `signal[1:3]=[2,0]`, both 1.0, count 8 | ✓ (see §7 obs. 1 for the window-8 annotation) |
| 4/5 | averaged `[1.0 ×8]`; forgetting `+1` → 7 windows, same values one shorter; skipped window 1.0 | reproduced exactly; `len(truncated)=7`, `truncated == correct[:-1]`, `signal[7:9]·box = 1.0` | ✓ |
| 5 | **Gotcha:** on a signal where the last sample matters the typo changes the answer silently | `[0,…,0,2]` 9 samples: correct last = 1.0, truncated last = 0.0, no exception | ✓ reproduces |
| 6/7 | `[0,0,1,1,0,0]`, peak 2; window slices (fixed) | §4 table | ✓ |
| 10 | solution: `windows: 7`; `smoothed: [0,0,0,0.5,1,1,1]`; `0.5` window = `[0,1]` | reproduced; `step[3:5]=[0.0,1.0]` | ✓ |
| 13/14 | `(1,1,4,5)·(1,1,2,2) → (1,1,3,4)`; grid `[[1,.5,0,.5],[.5,…],[0,.5,1,.5]]`; `manual matches: True`; `(4−2)+1=3`, `(5−2)+1=4` | reproduced; grid rows `[1,0.5,0,0.5]`, `[.5,.5,.5,.5]`, `[0,.5,1,.5]`; allclose True | ✓ |
| 16/17 | measured/formula `3,5,2,7`; 9 placements → 4; `padding=K//2`; row 1 skipped | reproduced all four rows; `3·3=9`, `2·2=4`; `(5+2−3)//1+1=5` | ✓ |
| 18/19 | `kH//2=1` → `(1,1,5,5)`; `6×6,k3,s2 → (1,1,2,2)`; last-row edit → `False`; next start row 4 needs rows 4,5,6 | reproduced; also editing the last **column** → `False`; starts `0,2` then row 4 impossible | ✓ |
| 22 | `(7,7)+P1+S2 → (4,4)`; `(7+2·1−3)//2+1=4`; padded width 9; starts 0,2,4,6 | reproduced; 4 placements | ✓ |
| 25/26 | weight `(2,1,3,3)`; numel 18; `conv(toy) (1,2,4,4)`; `(6−3)+1=4`; bias would add 2 | reproduced; bias=True layer = 20 params | ✓ |
| 27/28 | ch0 row2 `[0,0.3333,0.6667,1.0]`; ch1 row2 `[0,3,3,0]`; peak col 1; 1 per row × 3 rows = 3.0 | reproduced exactly; image first/last 3 columns 0/1; two tied maxima | ✓ |
| 29/30 | `(2,3,8,8)→(2,2,6,6)`; numel 54 = 2×3×3×3; `(8−3)+1=6`; 3× larger than 18; exact `RuntimeError` text | reproduced letter-for-letter: `Given groups=1, weight of size [2, 3, 3, 3], expected input[2, 1, 8, 8] to have 3 channels, but got 1 channels instead`; 54/18 = 3 | ✓ |
| 32/33 | pooled `[[5,8],[9,7]]`; sums 63.0 → 29.0 (> half lost); `5×5 → (1,1,2,2)`; discarded `20.0` larger than every pooled entry; 5th row/col uncovered | reproduced; 34/63 = 0.54 lost; `20.0 > max(pooled)`; windows cover rows 0–3 only | ✓ |
| 36 | `2×3×5×5 = 150`; output `(1,2,6,6)`; `10−5+1=6` | reproduced | ✓ |
| 38/39 | `(1,12,16)`; unique `[-1,1]`; `3 x 4` squares; 96 dark / 96 bright; 192 total; 12 squares | reproduced; `12*16=192`, `3*4=12`, half = 96 | ✓ |
| 40/41 | trace `(1,1,12,16)→(1,8,10,14)→(1,8,5,7)→(1,16,3,5)→(1,16,1,2)`; params 1248; `80+1168`; area 192→2; channels 1→16; `784→32` = 25,120; ~20× fewer | reproduced; `8·(9+1)=80`, `16·(72+1)=1168`; `784·32+32=25120`; `25120/1248=20.1`; m01_02 cell with `784*32+32` agrees | ✓ |
| 42/43 | first conv `(1,8,10,14)`; min/max `-1.5611 / 1.6706`; 4 panels of 8 maps; `figsize=(10,3)` | reproduced (seeded); display `1000x300 with 4 Axes`; `imshow` of 10×14 maps | ✓ |
| 44/45 | `logits (1,2)`; flat `32 = 16×1×2`; total `1314 = 1248+64+2`; Flatten `(1,16,1,2)→(1,32)` | reproduced | ✓ |
| 46/47 | `batched (1,2)`; `base(image) (16,1,2)`; `24×32 → (1,16,4,6)`; Flatten `(16,1,2)→(16,2)`; mat2 `(32,2)`; 384 features; both `addmm` texts | reproduced letter-for-letter: `… (16x2 and 32x2)` and `… (1x384 and 32x2)`; `16·4·6=384`; storage `nn.Linear(32,2).weight` is `(2,32)`, error's mat2 is `(32,2)` — the note matches the message | ✓ |
| 50 | `output (1,4)`; `parameters 468`; by hand `468`; `16→14→7→5→2`; `8·2·2=32` | reproduced; `40+296+132=468` | ✓ |
| 51 Ex A | response `[0,0,0,1,1,0,0]`; peak `3`; seven responses | reproduced | ✓ |
| 51 Ex B | `(1,1,10,14)`; `strong vertical edges 60`; max `6.0`; 140 placements; 60 = 6 cols × 10 rows | reproduced; `10·14=140`; boundary columns {2,3,6,7,10,11} × 10 rows = 60; `(−1·−1 + 1·1)·3 = 6` | ✓ |
| 51 | wrap-up restates 8 windows/`[1.0×8]`, spike `[0,0,1,1,0,0]` peak 2, shape ladder, 18, 54, `[[5,8],[9,7]]`, 63→29, 20.0, 96/96, 1248, 1314, 32→2 | every one reproduced from the rows above | ✓ |
| `FAST_DEMO=False` | 16/32 filters; base `(1,32,1,2)`; head 64 in-features; classifier `(1,2)` | emulated: all four shapes reproduced | ✓ |

**Cross-check count:** 34 ledger rows covering 55+ distinct numeric or printed-string claims; **all reproduce** except the illustrative ordering nit of §7.1 (whose printed value reproduces). Note for the record: `signal[7:9]` measures `[2.0, 0.0]`, not `[0.0, 2.0]` — cell 5's prose lists "the numbers `0.0` and `2.0`" order-agnostically, so it remains correct.

## 6. Coverage / fidelity vs the PDF slice (`dl`, pages 126–139)

- 1-D moving average on `[0,2,…,0]` with `[0.5,0.5]` and the `len − filter + 1` window count — matches Listing 3-1/pp. 126–127; re-implemented in `torch` and extended with a fresh truncated-loop gotcha (cell 4).
- 2-D convolution, the `0.5` soft border, "valid complete placements" — matches Listings 3-2/pp. 128–129; the notebook shrinks the 4×10 toy to 4×5 and re-derives the 3×4 grid by hand (cells 13/14).
- Sobel step detection — matches Exercise 3-1/p. 128; re-worded with a different signal and `F.conv2d` reshaping (wrap-up Exercise A).
- RGB multi-channel rule "one filter spans all input channels" — matches p. 130/Figure 3-3 (cells 23/29).
- Checkerboard `H=12, W=16, S=4`, values ±1, "three rows and four columns of 4×4-pixel squares", `12×16` pixels — matches Listing 3-3/pp. 131–132 exactly (cells 38/39).
- Hand-set filters with `conv.weight = nn.Parameter(...)`, `bias=False` — matches Listing 3-5's teaching move; the notebook upgrades the book's `(1,3)` kernels to 3×3 and says so in cell 28 ("only looks at the middle row").
- `conv → ReLU → pool` stack; `nn.Flatten` + `nn.Linear(32*1*2 → 2)` head; 16/32 widths — matches Listing 3-7/3-8 (cells 40/44 and the `else:` branch).
- Prewitt vertical edges — matches Exercise 3-5/p. 129; re-worded with measured counts and a fresh expected output (wrap-up Exercise B).
- Originality: 0 shared English 8-grams with the slice, longest shared run 16 API-name tokens; only fixture numerals and `nn.*` call tokens coincide.

## 7. Non-blocking observations (no rubric row fails; fix only if these cells are reopened)

1. **Cell 3 ASCII, window-8 annotation (ordering nit, measured):** the diagram's last line reads `window 8  [0  2]  →  0·0.5 + 2·0.5 = 1.0`, but measured window 8 is `signal[7:9] = [2.0, 0.0]`. The displayed dot product and the printed output (`1.0`) are correct, and the pre-code schematic is not a walkthrough of an executed cell; the executed walkthrough (cell 5) is accurate and order-agnostic. Recommended one-token fix on any future touch: `[2  0]  →  2·0.5 + 0·0.5 = 1.0`. Judged **non-blocking**: no executed number, shape, count, index, width or gotcha in a code walkthrough fails.
2. **Forward link:** cell 51 links `m03_02_cnn_classification.ipynb`, which is not authored yet (task `m03_02_cnn_classification` is `queued`). The path matches its manifest and this is the repo-wide forward-link convention — the same pattern exists in `m02_01`, `m05_01`, `m07_02`, `m09_03` (5 notebooks → 5 not-yet-authored targets). All *gap-API* links (rubric 4) and all prerequisite links resolve.
3. **JIT toy-cell sizes:** cells 13 (20 non-blank lines) and 32 (15) exceed STYLE §7's 2–8-line toy-cell guidance; both remain single-idea toy probes (manual reference loop / plain-vs-odd grid) that print shape/dtype and are explained in their walkthroughs. Acceptable; trim only if edited.
4. **Hand-built-kernel section is CPU-resident:** cells 25–32 create `conv`/tensors on the default device without `.to(DEVICE)`; they never reference `.cuda()`, and every tensor is on the same device, so it runs on any host. Informational.
5. **Curriculum scope (orchestrator-level, not an author defect):** the book's upsampling section (pp. 136–138, `nn.Upsample`) falls inside this task's PDF window but is in no M3 `required_lessons` (m03_02 starts at 3.5 on p. 140). Correct scoping for this task per its manifest; flagging only as a possible M3 coverage gap for the Orchestrator.
6. **`get_artifacts_dir()` is never called** — correct here: there is no file asset (the checkerboard is synthesised in memory), so there is no I/O to route. Rubric 8's artifact clause is vacuously satisfied, not missing.

## 8. Artifact / ownership / cleanup audit

- `books/` mtimes: 2026-12-11 19:12:21, 19:12:22, 2026-12-12 13:13:14 — all precede the author claim; no book touched.
- Governance (`AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `pyproject.toml`, `uv.lock`), `scripts/*`, `src/from_scratch_lib/common.py`, `tests/test_common.py`: mtimes ≤ 2026-12-12 16:34, all before the author window (17:47–17:49 local).
- `artifacts/tmp/m03_01_convolutions/`: absent. `artifacts/tmp/`: empty. No scratch left.
- Markdown hygiene: 0 duplicate prose sentences (>60 chars), 0 repeated fenced text blocks, 0 empty Markdown cells, 0 HTML comments; heading hierarchy `#` title → `##` lessons → `###` sub-parts is correct.
- Offline: no network imports or calls; no downloads; no API keys; no absolute paths; no `sys.path`, `os.chdir`, `.cuda()`.
- The only file this review wrote is the refreshed notebook output (QA scope) and this report.

## 9. VERDICT

**VERDICT: PASS — 10/10 rubric rows PASS.**

The prior defect (cell 7's mislabelled window slices) is corrected and independently re-measured. All 34 ledger entries — every gotcha, every count/index/width claim, every shape, every printed error string — reproduce against executed stdout. The one residual accuracy nit is the cell-3 ASCII window-8 ordering (§7.1, printed value still correct) and is explicitly non-blocking.

Transition executed: `in_review → ready_to_integrate`, `--review-report tasks/reviews/m03_01_convolutions.md`, `--verified-cmd "qa execute+validate+stats+rubric (7.2s cpu; 3 runs)"`, `--duration 7.2`.

No fixes required. If cell 3 is ever reopened, apply §7.1's one-token swap.

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 03_vision\m03_01_convolutions.ipynb (kernel=llm-reasoning-lab, code=19, cells=52)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 19/19 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0, 12 and 37 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 13/13 relative links resolve |
| Rewritten link labels | **PASS** — `02_tensors` -> **1.0 Tensors, computation graphs, and gradients**; `05_neural_networks` split by API into **1.5 Stacking neurons into a multilayer perceptron** (`nn.Sequential`) and **2.14 BatchNorm and LayerNorm** (`nn.Module`); cell 37 splits the same way. Headings verified verbatim |
| Referenced gap APIs | **PASS** — `nn.Module` (owner `m02_03_normalization_init`, §2.14) and `torch.randn` (owner `m01_01_neuron_classification`, §1.0) each have a reminder + resolving owner link; no non-M0 referenced API |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0, 12 and 37 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

