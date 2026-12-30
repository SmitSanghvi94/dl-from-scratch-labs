# QA Review — `m01_02_mlp_multiclass` (M1.2 Hidden Layers and Multiclass Classification)

| Field | Value |
| :--- | :--- |
| Task id | `m01_02_mlp_multiclass` |
| Notebook | `01_learning/m01_02_mlp_multiclass.ipynb` |
| Module / source | M1 · Learning from data / `dl`, printed p. 20–50 · PDF p. 50–80 (matches `page_start/page_end = 50/80`, `printed_pages = "20-50"`; the slice's footers read `20 … 48 Chapter 1`, i.e. physical = printed + 30) |
| Author | `author-wf6-m01_02_mlp_multiclass` (attempt 2; attempt 1 = `author-wf5-…`) |
| QA agent | `qa-wf6-m01_02_mlp_multiclass` (fresh: `author_history[-1] = author-wf6-… != qa-wf6-…`) |
| Claimed | 2026-12-12T11:18:20Z |
| Reviewed | 2026-12-12T~11:32Z |
| Verdict | **VERDICT: PASS — 10/10 rubric points** |
| Execution runtime | **9.7 s** reported by `nb_tool execute --device cpu --timeout 60`; wall clock **10.91 s** (includes `uv` startup) |
| Determinism | One full `nb_tool execute` plus one independent **in-process replay of all 23 non-starter code cells**: byte-identical stdout in **23/23** cells, zero exceptions, zero warnings. |
| Prior review | attempt-1 FAIL (rubric 5) on `[64]` "more training would not help" and `[35]` "larger loss". Both are re-measured below and **both fixes reproduce**. |
| Transition | `in_review → ready_to_integrate`, QA duration **609 s** |

---

## 1. Ten-point QA rubric table

| # | Rubric point | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → `PASS 01_learning\m01_02_mlp_multiclass.ipynb (kernel=llm-reasoning-lab, code=27, cells=72)`. Raw parse: `nbformat 4.5`, kernelspec `llm-reasoning-lab`, language `python`, **72/72** cells carry a cell `id` and all ids are unique, **27/27** code cells have a non-null `execution_count` (`1…27`, strictly sequential), **0** `error` outputs. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | `execute --device cpu --timeout 60` → `EXECUTED … in 9.7s` (exit 0, wall 10.91 s). `stats.tracebacks: 0`. The three deliberate failures are caught and printed as text, not raised: `mm` error [10], integer one-hot `RuntimeError` [40], missing-`Flatten` `addmm` error [55]. |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stub markers, no >40-line code wall | **PASS** | Exact `##` headings: `## 1.5 …` [3], `## 1.6 …` [17], `## 1.7 …` [29], `## 1.8 …` [45]. `stats.markdown_words: 9748` (floor 1600 for 4 lessons). QA word count per lesson **1775 / 1621 / 2023 / 4157** — the tail lesson is the **largest**, not truncated. Code cells per lesson **5 / 4 / 6 / 11** (floor 2 cycles). Longest code cell **29 lines** [57] (ceiling 40); next [55] 28, [46] 27, [24] 25, [59] 25. `stub_markers: []`, `starter_code_cells: 4`. |
| 4 | Every `owned_gap_apis` has a toy-tensor JIT micro-lesson before production use; every `referenced_gap_apis` reminder + working link | **PASS** | 4/4 owned APIs taught standalone first: `hidden layers` — [4] + toy [5] (4×2 → 4×3, prints raw potents and activations) + [6], **before** `nn.Sequential` use [8]; `nonlinear activation` — [18] + toy [19] (forward values **and** backward slopes `[0.0, 0.0, 1.0]`) + [20], **before** `nn.ReLU` production use [24]; `torch.argmax` — [30] + 3×4 toy [31] + [32], **before** production use [40]; `softmax classification` — [33] + toy [34] (softmax beside row-wise sigmoid) + [35], **before** production use [36]. 3/3 referenced APIs carry a one-sentence reminder **and** a resolving relative link: `nn.Linear` [7] → `../part0_pytorch_foundations/05_neural_networks.ipynb`; `nn.ReLU` [21] → same; `Dataset` [54] → `../part0_pytorch_foundations/06_data_loaders.ipynb`. |
| 5 | Every non-starter code cell followed by an accurate line-by-line walkthrough whose cited shapes/numbers match stdout, with a concrete gotcha that **reproduces** | **PASS** | All **23** non-starter code cells are followed by a dedicated walkthrough. Programmatic comparison of every walkthrough's first fenced `text` block against the recorded stdout: **166 quoted lines, 0 mismatches** (23/23 EXACT). Every one of the **32** re-run gotcha/behavioural claims reproduces (§3). The two attempt-1 failures are fixed and re-measured: `[64]` no longer claims more training would not help (it now says the stop is a *schedule decision* and the next cells run 4 more passes — measured `130/130`, `1.0`); `[35]` no longer says "larger" (direction-neutral, scoped to the measured `0.621627 → 0.883434`). |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + exactly 1 starter cell + collapsible `<details>` solution | **PASS** | 1.5: Key takeaway + `Try it yourself` [14] → `# Your code here` [15] → `<details>` [16]. 1.6: [26] → [27] → [28]. 1.7: [42] → [43] → [44]. 1.8: [68] → [69] → [70]. `starter_code_cells: 4` (exactly one per lesson), `details_blocks: 5` (four lesson solutions + wrap-up exercises [71]), `Try it yourself` ×4, `Key takeaway` ×4. |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX, links resolve | **PASS** | Originality vs PDF pp. 50–80: **0 shared 8-, 10- and 12-word shingles**, **0 shared exact sentences ≥8 words**; the only 6-gram hits are 2 degenerate numeric runs (`0 0 0 0 1 0`, `0 0 0 0 0 0`) that come from the gradient list in [20] vs the PDF's figure pixel dumps — not prose. ASCII diagrams: **4**, one per lesson — dense-stack shape flow [3], activation insertion/collapse [17], logits→softmax→argmax [29], PNG→flatten→dense→softmax pipeline [45]. LaTeX: **0** cells with odd `$$` or single-`$` counts (5 display equations in [17], [29], [39]). Links: **11/11** authored relative notebook links resolve (`m01_01…`, `m01_03_regression_batches.ipynb`, `02_tensors`, `05_neural_networks`, `06_data_loaders`). No duplicate Markdown cells, duplicate code cells, or repeated sentences ≥60 chars; max paragraph Jaccard **0.277** ([35] vs [41], related but not copied). |
| 8 | Artifact I/O via `get_artifacts_dir()`; device via `get_device()`; offline; `FAST_DEMO`/`else:` when required | **PASS** | Setup [1]: `set_seed(123)`, `DEVICE = get_device()`, prints `torch: 2.15.0+cpu`, `device: cpu`, `fixture dir: artifacts/fixtures/m01_mnist`; re-seeds at [1],[5],[8],[22],[24],[31],[34],[36],[38],[55],[57],[59]. The only file I/O location is `FIXTURE_DIR = get_artifacts_dir("fixtures/m01_mnist")` [1], used by [48]; all tensors move with `.to(DEVICE)` [50]. Scans find **no** absolute paths, `sys.path`, `os.chdir`, `.cuda()`, bare `except:`, HTTP URLs, or network imports; the only `open` is PIL reading fixture PNGs [50]. `requires_fast_demo: false` → no `FAST_DEMO`/`else:` pair is owed (`has_fast_demo: false`). **Offline verified**: a fresh-process re-render of the fixture reproduced all **530/530** PNGs **byte-identically** (`np.random.default_rng(123)`), so `FAST_DEMO`/execution performs **no** download. |
| 9 | Strict file ownership; promoted module/test (if any) matches `INTERFACES.md`, ruff + pytest, inline agreement | **PASS** | `promoted_module: null`, `test_file: null` → **no** ruff/pytest run and **no** module-vs-inline wrap-up cell is owed; `INTERFACES.md` contains no entry for this task. `owned_files` = only `01_learning/m01_02_mlp_multiclass.ipynb`; it is the only task file touched (mtime = QA's own re-execution refresh). No `src/`, `tests/`, `__init__.py`, `scripts/`, governance, or sibling-notebook edit is attributable to this task (mtime audit §6). |
| 10 | `./books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes are unchanged and predate every claim: `b1` 2026-12-11 19:12:21, `b2` 19:12:22, `dl` 2026-12-12 13:13:14. No repo file outside `tasks/` was modified inside the author's claim window (16:34:35–16:44:30 IST); the only governance churn (`STYLE_GUIDE.md` 16:34:15, `PROGRESS.md` 16:33:27) is Orchestrator-owned and predates the author claim. `artifacts/tmp/m01_02_mlp_multiclass/` is **absent**; `artifacts/tmp/` is empty (0 entries); the fixture directory holds exactly the 530 notebook-written PNGs under `mnist/` and nothing else. `tasks/requests/` empty. |

**Result: 10/10 PASS → VERDICT: PASS.**

---

## 2. Mechanical checks (verbatim)

```text
$ uv run python scripts/nb_tool.py execute 01_learning/m01_02_mlp_multiclass.ipynb --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\01_learning\m01_02_mlp_multiclass.ipynb in 9.7s (device=cpu, timeout/cell=60s)
# wall clock (Stopwatch around the command, includes uv startup): 10.91 s  [exit 0]

$ uv run python scripts/nb_tool.py validate 01_learning/m01_02_mlp_multiclass.ipynb --require-executed
PASS 01_learning\m01_02_mlp_multiclass.ipynb (kernel=llm-reasoning-lab, code=27, cells=72)
```

`nb_tool stats --json` (verbatim):

```json
{
  "total_cells": 72,
  "markdown_cells": 45,
  "code_cells": 27,
  "markdown_words": 9748,
  "avg_words_nontrivial_markdown": 216.6,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 27,
  "tracebacks": 0,
  "has_fast_demo": false,
  "stub_markers": [],
  "path": "01_learning\\m01_02_mlp_multiclass.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

`ruff` / `pytest`: **N/A** — `promoted_module: null`, `test_file: null`; no module, test, or library-check cell exists for this task.

Determinism: the recorded outputs were reproduced by an independent in-process replay of the 23 non-starter code cells — **23/23 byte-identical**, and a second full `nb_tool execute` in the previous round also matched. No cell output depends on wall-clock time or unseeded RNG.

---

## 3. Gotcha / behavioural-claim re-run register (every claim re-executed)

Every `> **Watch out:**` callout and every behavioural, count, index, or width claim was
re-executed from scratch on `torch 2.15.0+cpu` / CPU-only, against the notebook's own
fixture. **32/32 reproduce.** Both attempt-1 failures now pass (rows 18 and 27).

| # | Cell | Claim | Re-run measurement | Result |
| ---: | ---: | :--- | :--- | :--- |
| 1 | 10/11 | a single sample `x[0]` does **not** raise and returns `(1,)` | `mlp(x[0]).shape = (1,)`, no exception | **REPRODUCES** |
| 2 | 10/11 | `hidden @ w2` asks `4×3 @ 1×3` and raises the quoted `mm` error | `RuntimeError: mm: mat1 and mat2 shapes cannot be multiplied (4x3 and 1x3)` verbatim | **REPRODUCES** |
| 3 | 10/11 | `w2.T` makes the inner dimensions agree and returns `(4,1)` | `hidden @ w2.T` → `(4, 1)` | **REPRODUCES** |
| 4 | 10/11 | loop-appended `(1,)` results "broadcast into a nonsense matrix" | `torch.cat` of four `(1,)` → `(4,)`; `(4,) - (4,1)` → `(4,4)` | **REPRODUCES** |
| 5 | 19/20 | affine / ReLU values, `unchanged: False`, `(5,)` in / `(5,)` out | `[-5.0,-3.0,-1.0,1.0,3.0]` / `[0.0,0.0,0.0,1.0,3.0]`, `False` | **REPRODUCES** |
| 6 | 19/20 | ReLU slope `[0,0,1]` at `[-1,0,1]` (subgradient 0 at the kink) | `[0.0, 0.0, 1.0]` exactly | **REPRODUCES** |
| 7 | 22/23 | two linear layers collapse to one matrix to float32 precision | `allclose True`, max abs diff `2.384185791015625e-07`, merged weight `(2,1)` | **REPRODUCES** |
| 8 | 22/23 | adding biases does not prevent the collapse (bias folds in too) | `allclose True` on 8 samples with 4 hidden units and biases | **REPRODUCES** |
| 9 | 24/25 | width 2 stalls: `loss=0.693147`, probabilities all `0.5`, first hidden column all `0.0` | exactly `0.693147`, `[0.5,0.5,0.5,0.5]`, first column `[0.0,0.0,0.0,0.0]`; `ln 2 = 0.693147` | **REPRODUCES** |
| 10 | 25 | "extra training at this learning rate could not revive it" | same recipe **5 000** steps → `0.693147`, all `0.5`; **20 000** steps → `0.693147`, all `0.5` | **REPRODUCES** |
| 11 | 25 | a unit whose weighted sum is negative on every point receives zero gradient | pre-activations `[-2.2,-2.0,-2.0,-1.8]`; weight grad `[[0.0,0.0]]`, bias grad `[0.0]` | **REPRODUCES** |
| 12 | 24/25 | width 4 solves XOR: `0.000625`, probs `[0,1,0.998,0]`, hidden `4.757 / 1.807 / 3.775` | exact, including the quoted hidden matrix | **REPRODUCES** |
| 13 | 31/32 | `argmax(dim=1) = [0,1,3]` int64; flat `argmax()` = 0; picked scores | exact, incl. `0.30000001192092896` | **REPRODUCES** |
| 14 | 34/35 | softmax rows sum `1.0`; sigmoid rows `1.772198 / 1.5 / 1.5`; `softmax[0]/sigmoid[0]` | exact | **REPRODUCES** |
| 15 | 35/40/41 | probabilities to `F.cross_entropy` raise no error and give a **different** loss; `0.621627` vs `0.883434`; "squashed a second time" | no exception, **no warning**; `0.621627` / `0.883434`; manual `-(log(softmax(probs)))[true]` mean `= 0.883434`, allclose True | **REPRODUCES** (direction-neutral wording correct) |
| 16 | 36/37 | `p(true)` / `-log p`; mean by hand = `F.cross_entropy` = `0.58251`; `-log(1.0)` prints `-0.0` | exact; `repr(-log(1.0)) = '-0.0'` | **REPRODUCES** |
| 17 | 38/39 | CE gradient equals `(softmax - onehot)^T @ x / N` | loss `1.568921`, two identical grad matrices, `allclose True` | **REPRODUCES** |
| 18 | 40/41 | integer one-hot raises the quoted error; **float** one-hot is accepted and equals index form; `argmax` triple (this was the attempt-1 fix) | `RuntimeError: Expected floating point type for target with class probabilities, got Long` verbatim; float one-hot `allclose` True; `argmax(dim=1)=[0,2]`, `argmax()=0` | **REPRODUCES** |
| 19 | 46/47 | 10 glyphs of 7 rows × 5 columns; noise std 25; offsets `x0=5±3`, `y0=2±2`; `default_rng(123)` gives byte-identical images | glyph print `10 digits of 7 rows x 5 columns`; fresh render **530/530 `sha256`-identical** to disk | **REPRODUCES** |
| 20 | 48/49 | writer is idempotent (count match ⇒ no rewrite); names `0_000000.png…9_000039.png`; 400 + 130 = 530 | call left all **530 mtimes unchanged**; first/last train names exactly `0_000000.png` / `9_000039.png`; counts 400 / 130; temp-dir delete-one test rebuilt 20/20 | **REPRODUCES** |
| 21 | 50/51 | `(400,28,28) float32`, labels `int64`, pixels `0.0…1.0`, 40 per digit, test `(130,28,28)` | exact | **REPRODUCES** |
| 22 | 52/53 | 14×14 preview of 28×28; `ink pixels: 229 of 784`; remainder 555 | `229`, `555`, 14 lines × 14 chars | **REPRODUCES** |
| 23 | 55/56 | dataset 400/130; one sample `(28,28)`; batch `(32,28,28)` + `(32,)`; missing `Flatten` error `(112x28 and 784x32)`; 112 = 4×28 | exact verbatim error; `112 = 4 × 28` | **REPRODUCES** |
| 24 | 57/58 | MSE `0.1881 → 0.0899` over 40 epochs; row `0.097…0.1`; accuracy `0.3385`; the constant-`0.1` optimum is `0.09` | exact; accuracy = **44/130 = 0.3385**; `F.mse_loss(full 0.1, balanced one-hot) = 0.09` | **REPRODUCES** |
| 25 | 59/60 | 8 epochs: CE `2.1958 → 0.0546`; accuracy `0.9769` (=127/130); 13 batches/epoch; `2.1958` just under `ln 10 = 2.302585` | exact; `127/130`; `len(loader) = 13`; `ln(10) = 2.302585` | **REPRODUCES** |
| 26 | 61/62 | rows sum 13; per-class `[0.769,1.0,…]`; mistakes `[6,7,12]`; top logits `2.061/2.782/2.108`; skew would cost `3/57` vs `3/130` | exact; off-diagonal mass 3; `3/57 = 5.26 pp` vs `3/130 = 2.31 pp` (2.3×) | **REPRODUCES** |
| 27 | **64/66/67** | **attempt-1 FAIL fixed:** the page now says the 8-epoch stop is a *schedule decision*, and the four extra passes decide it — not that more training would not help | same architecture/seed/optimizer/batch/shuffle order: **12 epochs → `accuracy 1.0`, `130 of 130`, `mistakes now: []`**; extra losses `[0.0438,0.0336,0.0269,0.0176]` continue from `0.0546`; all three errors are true 0 → predicted 8 | **REPRODUCES (fixed)** |
| 28 | 65/66/67 | continuation keeps the *same* model and optimizer objects; the loader hands out "the same 400 images in a fresh shuffled order" | same `id(model)`; Adam state steps `104 → 156` (= 4 epochs × 13 batches, so state survived); every recorded epoch order is a permutation of `0…399`; continuation's first order ≠ 8-epoch last order | **REPRODUCES** |
| 29 | 26/28 | doubling every weight and bias doubles the scores but leaves the signs/predictions; threshold `0.25` sits between `0.0` and `3.0` | base `[0,1.5,1.5,0]` → doubled `[0,3,3,0]`, exactly 2×, predictions `[0,1,1,0]` both | **REPRODUCES** |
| 30 | 71 | Exercise A softmax/sigmoid sums; Exercise B parameter count 26,506 two ways | `softmax [0.6439,0.2369,0.0871,0.0321]` sum `1.0`; `sigmoid [0.8808,0.7311,0.5,0.2689]` sum `2.380797`; `by hand: 26506` / `verified: 26506` | **REPRODUCES** |
| 31 | 16 / 28 / 44 / 70 | the four lesson solutions print their quoted output | all four executed from their Markdown snippets: **EXACT** (`hidden: [0.7311, 0.5, 0.148, 0.7311]`, `scores: [0.0,3.0,3.0,0.0]`, `loss: 1.271543`/`accuracy: 0.6666666865348816`, `majority-class accuracy: 0.1`) | **REPRODUCES** |
| 32 | 12/13 | parameter inventory `9 + 4 = 13`; layer `D×H + H` | `0.weight (3,2)`, `0.bias (3,)`, `2.weight (1,3)`, `2.bias (1,)`; total 13; by hand `9 + 4 = 13` | **REPRODUCES** |

**32/32 behavioural/count/index/width claims reproduce. No rubric-5 failure.**

---

## 4. Quoted-number cross-check (≥8 required)

Programmatic comparison of **every walkthrough fenced output block** against recorded
stdout — **166 quoted output lines, 0 mismatched lines** — plus execution of all four
lesson solution snippets and both wrap-up exercises:

- Setup [2] four lines → [1]; hand-built layer [6] three shapes + per-row arithmetic → [5];
  packaged logits / `allclose` / hidden row [9] → [8]; the `(1,)` / `mm` / `(4,1)` triple
  [11] → [10]; parameter inventory [13] → [12]; ReLU values and gradient [20] → [19];
  collapse numbers [23] → [22]; both XOR runs [25] → [24]; argmax triple [32] → [31];
  softmax/sigmoid sums [35] → [34]; cross-entropy by hand `0.58251` [37] → [36]; gradient
  matrices `1.568921` [39] → [38]; the three traps [41] → [40]; glyph table [47] → [46];
  fixture counts [49] → [48]; tensor shapes [51] → [50]; ASCII digit + `229 of 784` [53] →
  [52]; batching + `addmm` [56] → [55]; MSE trajectory + `0.3385` [58] → [57]; CE
  trajectory + `0.9769` [60] → [59]; confusion matrix [62] → [61]; failure previews [64] →
  [63]; extended run [67] → [66].
- Solutions: [16] `hidden [0.7311,0.5,0.148,0.7311]`, `output [1.7381,-0.433]`,
  `parameters 22`; [28] `scores [0.0,3.0,3.0,0.0]`, `predicted [0,1,1,0]`; [44]
  `loss: 1.271543`, `accuracy: 0.6666666865348816`; [70] `majority-class accuracy: 0.1`.
- Wrap-up: [71] `softmax sum 1.0` / `sigmoid sum 2.380797`, `by hand: 26506` /
  `verified: 26506`.

---

## 5. PDF fidelity and originality (narrow slice, PDF p. 50–80)

`inspect_pdf.py pages dl --start 50 --end 80` (35→31 pages, exit 0). Page footers inside the
slice read `20, 22, … 48 Chapter 1`, confirming physical = printed + 30, so PDF 50–80 is
printed 20–50 — exactly the task manifest. The slice contains the two-/three-layer dense
sections, activation figures (Fig. 1-11), the softmax Eq. 1.9 and categorical cross-entropy
Eq. 1.10, RMSprop, and Project 1A *Classifying Handwritten Digits* (MNIST loading, confusion
matrix, failure analysis).

Fidelity spot-checks against the slice (all present): `60,000 training / 10,000 test images
… 28×28–pixel images`, `ReLU` (16 hits), `sigmoid` (40), `softmax` (15), `categorical
cross-entropy`, `confusion matrix` (21), `RMSprop` (12), `MNIST` (29), `hidden layers`,
`dense / fully connected`, `multilayer perceptron`, `LeCun`, `hidden_features`, `[32, 32]`,
learning rate `0.001`.

- The notebook's dense definition [3] matches the book's definition (every neuron wired to
  the next layer; "dense"/"fully connected"/"multilayer perceptron") with a freshly authored
  shape flow `(N,D)→(N,H)→(N,K)`.
- The linear-collapse derivation [17] and its numeric proof [22]–[23] go beyond the book's
  picture, and the XOR experiment [24]–[25] is freshly designed.
- Softmax `p_c = e^{z_c}/Σ e^{z_k}` [29] and `L = -Σ ỹ_c log p_c = -log p_true` match
  Eq. 1.9/1.10; both are computed by hand [36] and through `F.cross_entropy`.
- The 1.8 fixture keeps the real MNIST format: one 28×28 grayscale PNG per sample, `train/`
  and `test/` folders, filenames beginning with the label, `int(filename[0])` extraction,
  `sorted()` for platform-independent order, two hidden layers of 32, batch size 32, and a
  10×10 truth-rows/prediction-columns confusion matrix. The book's Deeplay RMSprop run is
  replaced by an honest from-scratch Adam run (disclosed at [60]); that is a legitimate,
  disclosed substitution, not a fidelity error.
- Originality: **0 shared 8-, 10-, 12-word shingles** and **0 shared exact sentences** (QA
  prose 8,371 words vs PDF slice 9,728 words). The two shared 6-grams are degenerate
  numeric runs (from the `[0.0, 0.0, 1.0]` gradient list vs the book's figure pixel dumps),
  not copied prose. Exercises [71] are freshly worded ("Book-inspired"), no book Listing,
  caption, or exercise sentence is copied.

---

## 6. Anatomy / gap-API / artifact / ownership audit

- Lesson rhythm: Markdown → Code → Markdown with **5 / 4 / 6 / 11** code cycles per lesson;
  every substantive code cell has a walkthrough that quotes the real output and reads it.
- Per lesson: 1 `Key takeaway` + 1 `Try it yourself` + exactly 1 `# Your code here` starter
  + 1 `<details>` solution; the wrap-up adds the fifth `<details>` block (two exercises).
- **8** `> **Watch out:**` callouts, ≥1 per lesson (1 / 2 / 2 / 3): [11]; [23],[25];
  [35],[41]; [56],[58],[62]. Each is specific to the code immediately above and each was
  re-run (§3).
- 4 ASCII diagrams, one per lesson that changes a shape or flow.
- Artifact I/O: reads/writes only under `get_artifacts_dir("fixtures/m01_mnist")`; 530
  deterministic PNGs; no absolute path, no `os.chdir`, no `sys.path`.
- Reproducibility: `set_seed(123)` before every random tensor/model at
  [1],[5],[8],[22],[24],[31],[34],[36],[38],[55],[57],[59]; `DEVICE = get_device()`; one
  full execution + one independent replay agree on every number; the fixture is
  byte-reproducible 530/530.
- Hygiene: zero stub markers, zero bare `except`, zero hard-coded `.cuda()`, zero network
  calls, no duplicate Markdown/code cells.
- Ownership: the only `owned_files` entry is the notebook, and its only recent mtime change
  is QA's own re-execution. No `src/`, `tests/`, `__init__.py`, `scripts/` or governance
  file falls inside the author's claim window; `books/` untouched.

---

## 7. Advisory observations (non-blocking)

1. **`has_fast_demo: false` is correct** (`requires_fast_demo: false` in the manifest): the
   demo sizes live directly in [1] and there is no download path at all, so no
   `FAST_DEMO`/`else:` pair is owed. The real-scale swap (real MNIST + larger counts) is
   disclosed in prose in [45]; an `else:` branch would be a nice-to-have, not a defect,
   because the fixture is genuinely tiny (whole page runs in 9.7 s).
2. **`write_split` rebuild is not byte-stable on a *partial* mismatch.** If one PNG is ever
   deleted, the rebuild draws from the RNG state advanced past the other split, so rebuilt
   images differ from the original set. The intact-fixture path and the full-fresh-render
   path are byte-identical today (530/530 verified), so no quoted number is affected.
   Re-seeding per split would make any rebuild byte-stable.
3. **`[58]` says argmax is "deciding on rounding noise" and, two sentences later, that the
   tiny differences are "reproducible per image".** Both statements are individually true
   (the score is deterministic), but the wording is slightly self-tensioned; a tighter
   phrase would be "falling back on tiny, consistent per-image offsets". Cosmetic only.
4. **`[35]`/`[41]` describe `F.cross_entropy` as applying "its own softmax"** where the
   implementation combines `log_softmax` and `nll_loss`. The pedagogical point (double
   normalisation changes the objective) and the measured `0.621627 → 0.883434` reproduce
   exactly; the shorthand is acceptable at this level.
5. Minor descriptive "just"/"simply" at [9], [37], [69] — descriptive, not dismissive
   filler; no rewrite required.

---

## 8. Verdict

**VERDICT: PASS** — 10/10 rubric points.

The attempt-2 notebook is complete and correct against its contract. It executes cleanly on
CPU in **9.7 s** (wall 10.91 s, well under the 60 s ceiling), validates with the
`llm-reasoning-lab` kernel, and its 27 code cells reproduce byte-identically in an
independent in-process replay. All **166** quoted output lines match executed stdout and all
**32** re-run behavioural/count/index/width claims reproduce, including the two claims that
failed attempt 1: `[64]` now frames the 8-epoch stop as a schedule decision and demonstrates
`130/130` after four extra passes, and `[35]` is direction-neutral and scoped to the measured
`0.621627 → 0.883434`. The four required lessons are fully built with JIT gap-API
micro-lessons, per-lesson Key Takeaway + Micro-Exercise + starter + `<details>`, four ASCII
diagrams, balanced LaTeX, resolving links, and clean `get_artifacts_dir()`/`get_device()`
usage. Prose is original against the PDF slice (0 shared 8/10/12-grams), the offline fixture
is byte-reproducible 530/530 with no network access, and ownership is clean (`books/`,
governance, `src/`, `tests/` untouched; no `artifacts/tmp` scratch remains). There is no
promoted module or test, so ruff/pytest and the module-vs-inline wrap-up do not apply.

Transitioned `in_review → ready_to_integrate` with this report, verified command
`qa execute+validate+rubric`, and QA duration **609 s**.

---

## M0-removal migration (2026-12-15)

**Verdict: PASS.** Independent QA `qa-m0-content` (did not author these edits) re-verified the M0-removal migration; task state remains `done` (no `task_ctl` transition). QA edited no notebook prose/code, `src/`, `tests/` or governance; the notebook was only re-executed to refresh outputs.

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Backup integrity vs `artifacts/archive/pre_m0_removal_backup.zip` | **PASS** | 72 → 88 cells. All 27 pre-existing code cells: 24 have identical source and output text; 3 edited only by adding `.eval()` — old[57]→[73] (`baseline`), old[59]→[75] (`improved`), old[66]→[82] (continuation) — and their output text is identical to the backup. 6 new code cells `[9],[27],[56],[63],[66],[71]`; new JIT blocks `[8]`–`[10]`, `[26]`–`[28]`, `[55]`–`[57]`, `[62]`–`[67]`, `[70]`–`[72]`; old [21] `Previously learned: nn.ReLU` removed and old [54] `Previously learned: Dataset` replaced by the Dataset/DataLoader JIT block; other Markdown edits `[0],[2],[7],[74],[76],[83],[87]`. Each `.eval()` difference judged: the stacks contain no dropout/batchnorm, so numbers do not change; the calls are correct train/eval hygiene around the already-present `.train()` calls. |
| Required lessons | **PASS** | Exact headings: `## 1.5 Stacking neurons into a multilayer perceptron` [3], `## 1.6 Why nonlinear activations matter` [20], `## 1.7 Softmax and cross-entropy for many classes` [34], `## 1.8 Training an MLP on handwritten digits` [50]. |
| Header / prerequisites | **PASS** | Prerequisites link M1.1 §1.0, §1.3, §1.4; "Previously learned features used" carries reminders + resolving links to M1.1 for `torch.tensor`, `nn.Linear`, `.parameters()`, `.numel()` (all four `referenced_gap_apis`, owner `m01_01_neuron_classification`), plus SGD and `F.binary_cross_entropy`; "New PyTorch features" lists all owned items (`hidden layer (concept)` singular covers `hidden layers`). |
| JIT micro-lessons | **PASS** | `nn.Sequential` [8]–[10] before production [11]; `nn.ReLU` [26]–[28] before [29]; `.to(device)` [55]–[57] before production [58]; `Dataset` [62]–[64] and `DataLoader` [65]–[67] before production [68]; `.train()`/`.eval()` [70]–[72] before production [73]. Every toy is executed and followed by a walkthrough quoting its output. `torch.argmax`, softmax, hidden layers, nonlinear activation and `nn.Flatten` are unchanged from the prior review. |
| Referenced gap APIs | **PASS** | 4/4 (`torch.tensor`, `nn.Linear`, `.parameters`, `.numel`) have one-sentence reminders + links to owner `m01_01_neuron_classification`; all resolve. |
| Quoted outputs / gotchas / solutions | **PASS** | Fresh replay of 33 code cells: 0 stdout mismatches; 29 output-quote blocks / 202 lines match the immediately preceding stdout (4 ASCII diagrams excluded); 6/6 expected blocks (19 lines; 4 solutions + 2 exercises) re-executed exactly. 6 new WOs verified: `Sequential` width mismatch `(5x3 and 4x2)` and no construction-time check [10]; `nn.ReLU` class in `Sequential` → `TypeError` [28]; `.to(DEVICE)` identity/CPU fallback [57]; `NoLen` → `TypeError: object of type 'NoLen' has no len()` [64]; `len(loader)=3` with short tail `(1,1)` [67]; `.eval()` does not disable autograd (`requires_grad: True`) [72]. New eval sentences at [74]/[76]/[83] match the executed loops; [74]'s prior gotcha text is unchanged and its output is unchanged. |
| Depth floors + Enki rhythm | **PASS** | `stats`: 88 cells (55 md / 33 code), markdown words **12,426** (`11,096` fences stripped; 4-lesson floor 1,600), `details_blocks: 5`, `starter_code_cells: 4`, `tracebacks: 0`, `stub_markers: []`. Per lesson (md words / non-starter code / `Watch out`): 1.5 1,915/5/2; 1.6 1,576/4/3; 1.7 1,628/5/2; 1.8 4,521/14/7 (tail largest). Every lesson has Key takeaway + Try it yourself + exactly 1 starter + `<details>`; 4 ASCII diagrams; longest code cell **30 lines** [73]; no duplicate cells. |
| Execution / validation | **PASS** | `execute --device cpu --timeout 60` → **8.4 s** in-tool (wall 9.47 s, exit 0); `validate --require-executed` → `PASS … (kernel=llm-reasoning-lab, code=33, cells=88)`; `read-outputs` exit 0; notebook JSON `nbformat 4.5`, 88/88 unique ids, execution counts 1–33, 0 error outputs. |
| Banned refs / links / course check | **PASS** | 0 occurrences of `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0`, or stale old lesson citations; **12/12** relative links resolve; `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`. |
| Ownership / hygiene | **PASS** | `books/` and `src/`/`tests/` untouched since before the migration; fixture dir holds only the 530 deterministic PNGs; `artifacts/tmp/m01_02_mlp_multiclass/` absent; only owned notebook outputs refreshed (execution metadata/chunking; all output text byte-identical). |

**Runtime / cells checked.** 8.4 s in-tool (wall 9.47 s); 88 cells total, 33 code cells replayed, 6 solution snippets, 29 output-quote blocks / 202 lines, 6 new `Watch out` callouts, 4 ASCII diagram blocks.
**Findings.** None blocking.
