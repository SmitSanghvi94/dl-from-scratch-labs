# QA Review — `m02_02_regularization` (M2.2 Regularization and Generalization)

| Field | Value |
| :--- | :--- |
| Reviewer | `qa-wf9-m02_02_regularization` (fresh: `author_history[-1] = author-wf9-m02_02_regularization`) |
| Task | `tasks/items/m02_02_regularization.json` · wave 7 · attempts 1/2 · `promoted_module: null`, `test_file: null` |
| Notebook | `02_training/m02_02_regularization.ipynb` — 58 cells (36 Markdown / 22 code) |
| Source slice | `dl` PDF pp. 103–124 (printed 73–94) · `requires_fast_demo: false` |
| Claimed | 2026-12-12T13:36:05Z (`review → in_review`, status checked atomically) |
| Reviewed | 2026-12-12T13:47Z · host Windows 11 x86_64, CPU-only, torch 2.15.0+cpu |
| Execution runtime | **19.2 s** reported by `nb_tool.py execute --device cpu --timeout 60`; wall clock **20.32 s** including `uv` startup, exit 0 |
| Determinism | Fresh-process replay: **22/22 code-cell stdout blocks byte-identical** to stored outputs |
| Promoted module / test | `null` / `null` → ruff, pytest and the module-vs-inline wrap-up cell are **N/A** |
| Verdict | **PASS — 10/10 rubric points** (5 non-blocking advisories, §9) |

---

## 1. Commands executed (verbatim)

```text
uv run python scripts/task_ctl.py claim --role qa --agent qa-wf9-m02_02_regularization \
    --task-id m02_02_regularization --json
  -> claimed non-null, status review -> in_review, claimed_at 2026-12-12T13:36:05Z

uv run python scripts/nb_tool.py execute 02_training/m02_02_regularization.ipynb --device cpu --timeout 60
  -> EXECUTED F:\PyWorkings\LLMTutSebastianRuska\02_training\m02_02_regularization.ipynb
     in 19.2s (device=cpu, timeout/cell=60s)          [exit 0]
  -> WALL_CLOCK_SECONDS: 20.32  (Stopwatch around the command, includes uv startup)

uv run python scripts/nb_tool.py validate 02_training/m02_02_regularization.ipynb --require-executed
  -> PASS 02_training\m02_02_regularization.ipynb (kernel=llm-reasoning-lab, code=22, cells=58)  [exit 0]

uv run python scripts/nb_tool.py stats 02_training/m02_02_regularization.ipynb --json        (verbatim in §2)
uv run python scripts/nb_tool.py read-outputs 02_training/m02_02_regularization.ipynb --max-chars 3000
```

Independent verification (all in a fresh interpreter, re-executing the notebook's own cells in order):

- Replay of all 22 code cells: **22/22 stdout blocks byte-identical**, 0 tracebacks, 0 error outputs.
- All 16 `Executed:` fenced blocks machine-compared to refreshed stdout: **67/67 quoted lines match, 0 mismatches**
  (the only other `text` fences are ASCII diagrams in [2], [21], [35], [46]).
- All 7 solution / exercise expected-output blocks re-executed: **7/7 exact** (§7).
- 18 gotcha / behavioural assertions re-run on torch 2.15.0+cpu: **18/18 reproduce** (§6).
- 22 derived count/index/width/ratio values re-measured at full precision (§5).
- No `git` used (per QA brief); notebook/source/test/governance files were not edited by QA.

## 2. `stats` snapshot (verbatim, after this QA execution)

```json
{
  "total_cells": 58,
  "markdown_cells": 36,
  "code_cells": 22,
  "markdown_words": 9239,
  "avg_words_nontrivial_markdown": 256.6,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 22,
  "tracebacks": 0,
  "has_fast_demo": false,
  "stub_markers": [],
  "path": "02_training\\m02_02_regularization.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

## 3. Runtime, schema, determinism

- `nbformat 4.5`; `metadata.kernelspec.name = "llm-reasoning-lab"`; `language_info.name = "python"`,
  `version 3.12.12`; execution counts are `1..22`, unique and complete; no error/stderr outputs in any cell.
- `execute --device cpu --timeout 60` → **19.2 s** (wall 20.32 s), far under the 60 s ceiling.
  `requires_fast_demo: false`, so no `FAST_DEMO`/`else:` pair is owed; `has_fast_demo: false` is consistent.
- Determinism: every code cell was re-executed in one fresh process and its captured stdout compared with the
  stored stream output — 22/22 identical; the fixture is regenerated only when missing and the split/generators
  are seeded (`Generator().manual_seed(7/11/21)`, `set_seed(3/0/21/5)`).

## 4. Ten-point QA rubric table

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `nbformat 4.5`, `kernelspec.name = llm-reasoning-lab`, `language_info = python 3.12.12`; `validate --require-executed` PASS (58 cells, 22 code); execution counts `1..22` unique; 0 error outputs, 0 tracebacks; 0 exact-duplicate cells |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s when `requires_fast_demo` | **PASS** | `execute --device cpu --timeout 60` → **19.2 s** (wall 20.32 s), exit 0, 0 tracebacks. `requires_fast_demo: false`, so the ceiling does not apply; 19.2 s is anyway far below it. Fresh replay reproduces all 22 stdout blocks byte-for-byte |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stub markers, no >40-line code wall | **PASS** | Exact `##` headings: **2.9** `Overfitting, underfitting, and the generalization gap` [2], **2.10** `Weight decay and dropout` [21], **2.11** `Early stopping and model selection` [35], **2.12** `Data augmentation as regularization` [46] — all four task strings verbatim. Depth: 9,239 markdown words (floor 1,600 for 4 lessons); per-lesson prose **2,852 / 1,660 / 1,328 / 1,291** words; code cells per lesson **8 / 5 / 4 / 4** (floor 2 cycles); exactly 4 starter stubs [19]/[33]/[44]/[55]; `stub_markers: []`; longest code cell **29 lines** [12] (40-line ceiling); tail lesson 2.12 has 4 code cells [48]/[50]/[52] and three `<details>`-backed practice blocks — no compression |
| 4 | Every `owned_gap_apis` has a toy-tensor JIT micro-lesson before production use; every `referenced_gap_apis` reminder + working link | **PASS** | Owned 5/5 taught just-in-time with md → toy code → walkthrough: `overfitting` [7]→[8]→[9] before the first measured gap [14]–[17]; `weight decay` [22]→[23]→[24] (`nn.Parameter`, zero-grad AdamW step) before the sweep [25]; `nn.Dropout` [27]→[28]→[29] (10-activation toy: 6/10 zeros, survivors ×2.0, eval identity) before its first active training use [30]; `early stopping` [36]→[37]→[38] (6-value curve, clone/restore, shallow-copy demo) before checkpoints/patience [39]–[41]; `data augmentation` [47]→[48]→[49] (jitter + x1-mirror label check) before the sweep [50]. Referenced: `train/validation/test split` reminder in [2] + link `../01_learning/m01_03_regression_batches.ipynb` resolves; `torch.optim.AdamW` reminder in [0]/[13]/[22] + link `m02_01_optimizers.ipynb` resolves. Advisory A5 on helper-parameter ordering and toy dtype printing |
| 5 | Every non-starter code cell followed by an accurate line-by-line walkthrough whose cited shapes/numbers match actual stdout, with a concrete gotcha that reproduces | **PASS** | The 16 output-producing cells [3]/[5]/[8]/[10]/[12]/[14]/[16]/[23]/[25]/[28]/[30]/[37]/[39]/[41]/[48]/[50]/[52] are each followed by a walkthrough ([4]/[6]/[9]/[11]/[13]/[15]/[17]/[24]/[26]/[29]/[31]/[38]/[40]/[42]/[49]/[51]/[53]); cell [13] carries its gotcha inline (shallow-copy + train/eval trap). **67/67 quoted output lines match refreshed stdout**; every derived number re-measured (§5); 18 gotcha/behavioural assertions reproduce (§6). Advisory A4 lists three wording imprecisions that do not misstate any executed stdout |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | 2.9: `### Key takeaway` + `### Try it yourself` [18] → `# Your code here` starter [19] → `<details>` [20]. 2.10: [32] → [33] → [34]. 2.11: [43] → [44] → [45]. 2.12: [54] → [55] → [56]. Plus wrap-up exercises `<details>` [57]. `starter_code_cells: 4` (exactly one per lesson, comment stubs only), `details_blocks: 5` |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | Originality vs the narrow `dl` slice pp. 103–124: **4 shared 8-word shingles of 8,484** (one attributed clause in the wrap-up exercise, advisory A2); no copied explanation, analogy, caption, or walkthrough. ASCII diagrams **4**, one per lesson: train/val curves + gap [2], decay-vs-weight [21], validation minimum + patience [35], augmentation copies [46]. LaTeX: every cell containing `$` has an even count (cells 21, 22, 27, 46, 47, 49); 0 brace mismatches in `$...$` expressions; all symbols defined in words. Links: 6/6 relative links resolve on disk. Duplicate Markdown: 0 exact duplicate md cells, 0 repeated ≥60-char sentences, 0 md pairs with 5-word Jaccard > 0.10, 0 cross-notebook exact duplicates vs `01_learning/`+`02_training/` siblings |
| 8 | Artifact I/O uses `get_artifacts_dir()`; device uses `get_device()`; `FAST_DEMO = True` and faithful `else:` both valid when required | **PASS** | [1] `set_seed(123)`, `DEVICE = get_device()`, prints `torch: 2.15.0+cpu` / `device: cpu`; `DATA_DIR = get_artifacts_dir("fixtures/m02_regularization")`. Fixture [3] `data_gap_2d.csv` (2,420 B, header `x0,x1,y`, 40 rows) is written once under `artifacts/fixtures/m02_regularization/` with `Generator().manual_seed(7)`, reloaded through the same `load_fixture`, and moved with `.to(DEVICE)`; model in [10] `.to(DEVICE)`. No network/API-key/gated imports (0 hits for `http`, `requests`, `urllib`, `hf_hub`); no `.cuda()`, no absolute paths, no `sys.path`, no `os.chdir`, no bare `except:`. `requires_fast_demo: false` → no `FAST_DEMO`/`else:` owed; `has_fast_demo: false` consistent |
| 9 | Strict file ownership; promoted module/test (if any) match `INTERFACES.md`, pass ruff + pytest, and match the inline implementation | **PASS** | `promoted_module: null` / `test_file: null` → no signature check, no ruff/pytest, no module-vs-inline wrap-up cell (correctly absent). Ownership: the only task file is `owned_files[0]` `02_training/m02_02_regularization.ipynb`, whose mtime 19:06:34 is this QA output refresh. Author window 12:57:02Z–13:27:46Z (local 18:27–18:57): `books/`, governance and `scripts/` all predate it; the newest `src/`+`tests/` writes (18:30:14 `book1/modules.py`, 18:36:39 `tests/book1/test_modules.py`) fall inside the **concurrent** `m02_03_normalization_init` window (claim 12:57:04Z, transition 13:35:11Z) and are that task's declared `owned_files` — not attributable to this task. No `__init__.py`, `PROGRESS.md` or governance write by this task |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11 19:12:21/22 and `dl` 2026-12-12 13:13:14Z — all before the author claim; governance newest `STYLE_GUIDE.md` 16:34:15 local, `scripts/` newest 13:34:52Z, `PROGRESS.md` 12:25:34Z — all before 12:57:02Z. `artifacts/tmp/` is empty (no `m02_02_regularization/` dir); only the intended fixture lives under `artifacts/fixtures/m02_regularization/`. QA scratch scripts were written to `%TEMP%`, not the workspace |

**Result: 10/10 PASS → VERDICT: PASS.** Advisories A1–A5 in §9 are non-blocking and change no executed output.

## 5. Quoted-number cross-check (≥8 required; 67 quoted lines + 22 independent re-measurements)

67/67 lines inside the 16 `Executed:` blocks are verbatim stdout. Independently re-measured derived values:

| Claim (cell) | Text | Fresh measurement |
| :--- | :--- | :--- |
| params [11]/[57] | `17025`, `709.375`, `384 / 16512 / 129` | `2·128+128 + 128·128+128 + 128+1 = 17025`; `17025/24 = 709.375`; pieces `384 / 16512 / 129` exact |
| split [6] | `24 8 8`, means `+0.1894 / −0.1115 / +0.1858`, `−0.0390 / −0.0263 / −0.0813` | exact (from [5] stdout; `int(0.6·40)=24`, `int(0.2·40)=8`, remainder 8) |
| toy [9] | degrees `1/3/11` → `2/4/12` weights; `0.022472/0.051989`, `0.000350/0.017836`, `0.000000/0.030096` | exact; grid error U-shape confirmed (`0.017836 < 0.030096`) |
| baseline [15] | `51.2` gap ratio, `eleven times`, `four and a half times` the noise floor | `0.100835/0.001971 = 51.1524`; `0.021830/0.001971 = 11.074`; `0.100835/0.0225 = 4.4815` |
| underfit [17] | `0.070752 / 0.061296`, `35 times`, `1.6 times` | `0.070752/0.001971 = 35.89`; `0.100835/0.061296 = 1.645` |
| no-skill [4] | `0.767² ≈ 0.588` | `y.std() = 0.767`, `0.767² = 0.5882` |
| wd sweep [26] | norms `20.805 → 11.621/10.214/7.223`; `0.049181` less than half `0.100835` | exact; `0.049181 < 0.0504175` |
| dropout toy [29] | `6 of 10` zeros; survivors `2.0`; rescale `2.0` | exact; `1/(1−0.5) = 2.0` |
| dropout run [31] | `thirteen times`; `about 21% lower` best val | `0.025705/0.001971 = 13.04`; `(0.020167−0.015899)/0.020167 = 21.16%` |
| checkpoint [40] | `0.013479` vs `0.056354`; `99.0` vs `3.0`; `5.0 → 3.0` | `0.056354/0.013479 = 4.18`; exact; exact |
| patience [42] | `25`/`65` epochs; `0.043487` more than double best; `forty extra epochs` | exact; `0.043487/0.020167 = 2.156`; `65−25 = 40` |
| jitter [51] | `0.012507` six times baseline; `roughly halves`; `twelve-fold` | `0.012507/0.001971 = 6.34`; `0.100835/0.054781 = 1.84`; `0.023127/0.001971 = 11.73` |
| jitter 0.40 [56] | `0.075681 / 0.135694 / 0.076224`; `three to six times` noise floor | exact; `3.36× / 6.03×` |
| dress [57] | `more than sevenfold` training rise at wd 0.30 | `0.015121/0.001971 = 7.67` |
| mirror [53] | rows `24 → 48`; `0.054797` val; `0.032136` test | exact |
| even-target [49] | `0.0` vs `0.9433703422546387`; mean `0.038994` = sign flip of `−0.0390` | exact; `−(−0.038994) = +0.038994` |
| width exercise [57] | `105` params; `4.375` per sample; `0.001739/0.102421` | exact |
| batches [13] | `three batches per epoch` | `24 rows / batch 8 = 3` |

Loose prose ratios disclosed in advisory A3 (exact printed values quoted beside them):
[40] "about ten times" = **11.07×**; [9] "nearly double" = **1.69×**; [34] "barely moved" = **−10.7%**.
No quoted stdout line is wrong.

## 6. Gotcha / behavioural re-run ledger (18/18 reproduce on torch 2.15.0+cpu)

| Cell | Claim | Fresh measurement |
| ---: | :--- | :--- |
| [4] | `(8,1)` prediction − `(8,)` target silently broadcasts | `(torch.zeros(8,1) − torch.zeros(8)).shape = torch.Size([8, 8])` |
| [6] | validation and test pools hold 8 rows each | `8 / 8` from [5] stdout |
| [9] | 12 weights for 5 points fits exactly and is not the smooth fit | `train 0.000000`, grid `0.030096 > 0.017836` |
| [11] | parameter count is measured, not guessed | `17025`, `709.375`, `(8,2)` batch |
| [13] | `state_dict()` hands out references → checkpoint must clone; `mse` switches to eval | shared `99.0` vs cloned `3.0`; `mse` calls `model.eval()` (wording advisory A4) |
| [15] | validation wobbles far more than training after the best epoch | `0.020167 → 0.062582` (val) vs `0.021830 → 0.011344` (train) |
| [17] | the model with worse training loss has the lower validation loss | `0.070752 train / 0.061296 val` vs `0.001971 / 0.100835` |
| [24] | decoupled shrink is `1 − lr·wd` and acts with zero gradient | `1.0 → 0.95` at `lr=0.1, wd=0.5` |
| [26] | `weight_decay` also shrinks biases | zero-grad `nn.Linear(2,1)`, `wd=0.5`: weight ratios `[0.95, 0.95]`, bias ratio `0.95` |
| [29] | train mode differs per call; eval is deterministic and stays eval until `.train()` | two masks differ; eval returns ones; `d.training` `True → False` after `.eval()` and stays `False` after a call |
| [31] | dropout needs a longer budget for its good checkpoint (800 vs 400 epochs) | best `0.015899 @ 49` vs `0.020167 @ 15` |
| [38] | without restore you ship the stop-epoch weights | stop weight `5.0` → restored `3.0`; shared `99.0`, cloned `3.0` |
| [40] | test is evaluated twice here, for already-decided models | [39] prints test for exactly 2 models |
| [42] | `patience` is anchored to the best epoch, not the previous one | [41] stops at 25/65, best epoch 15 in both |
| [49] | mirror preserves a target even in x1; a linear term breaks | `0.0` vs `0.9433703422546387` |
| [51] | monitor measures clean rows while the optimizer steps on jittered batches | `mse(model, xt, yt)` uses clean pools; `xb` receives `augment_sigma·noise` |
| [53] | mirrored pool contains the originals, so train losses are not comparable | `torch.cat([x_train, mirror])` → 48 rows |
| [11] | `dropout=0.0` baseline is the plain deterministic model | `Dropout(0.0)` is the identity; two forwards equal |

## 7. Solution / exercise expected-output blocks re-executed (7/7 exact)

| Cell | Expected output in notebook | Fresh measurement |
| ---: | :--- | :--- |
| [20] | `epoch 1200 | train 0.001696 | val 0.095115 | gap 0.093419` | identical |
| [34] | `weight_decay=1.0 | train 0.014866 | val 0.063539 | |w| 6.449` | identical |
| [45] | `patience=2 | epochs run 7 | best epoch 5 | best val 0.045318` | identical |
| [56] | `jitter 0.40 | train 0.075681 | val 0.135694 | test 0.076224` | identical |
| [57] Ex A | `105`; `8 | 0.001739 | 0.102421 | 0.100682`; `128 | 0.001971 | 0.100835 | 0.098863` | identical |
| [57] Ex B | `seed 6 | val 0.126436 | best 0.012109 @ 15`; `seed 7 | val 0.104263 | best 0.018877 @ 8` | identical |
| [57] Ex C | `epochs run: 28 | best epoch: 18 | best val: 0.027626 | val at stop: 0.100686` | identical |

## 8. Lessons, gap APIs, PDF fidelity, originality, artifacts, ownership

- **Required lessons** — four exact task strings as `##` headings [2], [21], [35], [46]; each has 3–8
  Markdown→Code→Markdown cycles, a Key Takeaway/Micro-Exercise/starter/`<details>` block, an ASCII diagram,
  and ≥3 `> **Watch out:**` callouts (6/4/3/3). Tail lesson 2.12 is not rushed (4 code cells, 3 walkthroughs,
  jitter + mirror sweeps, numeric label-invariance check).
- **Gap APIs** — all five owned items have a genuine standalone toy-tensor micro-lesson *before* the lesson's
  first active use (cell map in row 4); both referenced APIs get a one-sentence reminder plus a resolving
  relative link. See advisory A5 for the helper-parameter ordering and toy dtype printing.
- **PDF fidelity (narrow slice `dl` pp. 103–124 = printed 73–94)** — the slice covers the end of batch-training,
  the train/validation/test roles and 70% rule (pp. 103–104), overfitting/underfitting and the train-vs-val MSE
  curves (p. 107), the note that validation error fluctuates and "many ad hoc rules" exist for spotting
  overfitting (p. 103, echoed in [45]), and exercises 2-22/2-23 (p. 109, adapted as wrap-up Exercises A/C).
  The notebook's overfitting/underfitting/gap/split statements agree with the slice and are freshly worded;
  its split is 60/20/20 (24/8/8) rather than the book's ~70%, which it never claims to copy. Weight decay,
  dropout and data augmentation do not appear in this slice (advisory A1), yet their textbook facts are
  correct and were verified by execution: AdamW decoupled shrink `1−ηλ` [23]/[24], dropout `1/(1−p)` with
  eval identity [28]/[29], and the target's evenness in `x1` [48]/[49].
- **Originality** — 4 shared 8-word shingles out of 8,484 notebook shingles (0.05%), all from one attributed
  clause ("…prediction quality and overfitting depend on the representational power…", [57] Exercise A,
  quoting book exercise 2-22); no shared 8-gram anywhere else. Advisory A2 recommends rewording that clause.
- **Links** — 6 relative links, **6 resolve**: `m02_01_optimizers.ipynb` ([0], [2], [13], [22], [26], [32]),
  `../01_learning/m01_03_regression_batches.ipynb`, `../part0_pytorch_foundations/05_neural_networks.ipynb`,
  `../part0_pytorch_foundations/07_training_loop.ipynb`, `../part0_pytorch_foundations/08_save_load.ipynb`,
  `m02_03_normalization_init.ipynb` (next-notebook link, file exists).
- **Artifacts / offline / device** — `get_artifacts_dir()` only; one 2,420-byte CSV fixture with the real
  loader path; no network, no API keys, no downloads; `set_seed(123)` + printed `torch`/`DEVICE`; private
  seeded generators for every random draw; no hardcoded CUDA.
- **Ownership / governance / scratch** — rows 9–10; `books/` and governance untouched in the author window;
  `artifacts/tmp/<task_id>/` absent; 0 duplicate Markdown; no `git` operations.
- **Promoted module / test** — `null`, so `ruff`/`pytest` and the module-vs-inline wrap-up cell are N/A
  (correctly not present; the wrap-up [57] instead links the next notebook and adds book-inspired exercises).

## 9. Advisories (non-blocking; none changes an executed output)

- **A1 — upstream slice metadata (Orchestrator, not the Author).** Manifest `page_start/page_end = 103–124`
  (`dl`, printed 73–94) contains no weight-decay, dropout or data-augmentation material, so lessons 2.10 and
  2.12 are supported by standard references beyond the slice. Same class as the accepted `m02_01` A1.
  No notebook change required; consider reconciling the slice metadata later.
- **A2 — one attributed verbatim clause.** [57] Exercise A says "The book asks how prediction quality and
  overfitting depend on the representational power of the network", reusing the book's exercise-2-22 wording
  (4 shared 8-grams). It is attributed and every other shingle is original; rewording the clause would make
  the originality check exactly zero.
- **A3 — three loose prose ratios.** [40] "about ten times" (measured **11.07×**; [15] calls the same ratio
  "eleven times"), [9] "nearly double" (measured **1.69×**), [34] "barely moved" (measured **−10.7%**:
  `6.449` vs `7.223`). The exact printed numbers sit next to each phrase; no stdout mismatch.
- **A4 — three wording imprecisions (measured).** (i) [36] "the curve's last value is at epoch 5": the
  six-entry curve's final entry is `1.6` at epoch 6, which the loop never inspects — the last value the walk
  *reaches* is epoch 5 (`1.7`). (ii) [2] "the test set is opened once, at the end": test values are read in
  [39] (2 models), [50] (4 settings) and [52] (2 models) — 8 report-only evaluations, all after
  validation-based selection; [40] itself discloses "evaluated twice here". (iii) [13] "`mse` below ends with
  `model.eval()`": `mse` calls `model.eval()` as its first statement. The mechanisms described are correct;
  recommend tightening the wording.
- **A5 — gap-API helper ordering and toy dtype.** `make_model` [10] and `train_model` [12] expose
  `dropout`/`weight_decay`/`augment_sigma`/`patience` as inert defaults before their JITs [22]–[24],
  [27]–[29], [36]–[38], [47]–[49]; each is explained in the 2.9 walkthroughs [11]/[13], and every JIT precedes
  the first *active* (non-default) use [25]/[30]/[41]/[50]. The toys print shapes ([8], [48]) or values
  ([23], [37], [49]) but not an explicit dtype, which STYLE_GUIDE §7.2 suggests. Cosmetic only.

## 10. Verdict

**VERDICT: PASS — 10/10 rubric points.** The four required lessons are present at full depth (9,239 markdown
words; 8/5/4/4 code cells), every owned gap API has a just-in-time toy micro-lesson before its first active
use and both referenced APIs link to resolving owner notebooks, all 16 executed-output blocks quote stdout
exactly (67/67 lines), all 18 gotcha/behavioural assertions and all 7 solution/exercise expected outputs
reproduce exactly, all 22 derived count/index/width/ratio values re-measure correctly, prose is original
against the narrow PDF slice (4/8,484 shingles, one attributed clause), artifacts/device/offline/links/
ownership/duplicate-Markdown/scratch hygiene are clean, and `promoted_module`/`test_file` are `null` so
ruff/pytest and the module-vs-inline check are N/A.

Measured runtime: **19.2 s** (`nb_tool execute --device cpu --timeout 60`; wall 20.32 s including `uv` startup).
Determinism: fresh-process replay **22/22** stdout blocks byte-identical.

Transition: `in_review → ready_to_integrate` with this report,
`last_verified_cmd = "qa execute+validate+stats+read-outputs+rubric"`, QA duration **713 s**.
QA made no notebook prose/code, `src/`, `tests/` or governance edits; the notebook's outputs were refreshed
by the required `execute` run, and no QA scratch was left in `artifacts/tmp/` (scripts were kept in `%TEMP%`).

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 02_training\m02_02_regularization.ipynb (kernel=llm-reasoning-lab, code=22, cells=58)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 22/22 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 15/15 relative links resolve |
| Rewritten link labels | **PASS** — `08_save_load` -> **2.4 Train, validation, and test splits**; `05_neural_networks` split by API into **1.5 Stacking neurons into a multilayer perceptron** (`nn.Sequential`) and **1.6 Why nonlinear activations matter** (`nn.ReLU`); `07_training_loop` -> **1.3 Loss, gradients, and the first learning step**. The existing M1.3 link was relabelled from “mini-batches and splits” to **2.4 Train, validation, and test splits** (same target); headings verified verbatim |
| Referenced gap APIs | **PASS** — `train/validation/test split` (owner `m01_03_regression_batches`, §2.4) has a reminder + resolving owner link in cell 0; non-M0 `torch.optim.AdamW` (owner `m02_01_optimizers`) link preserved |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

