# QA Review — `m01_01_neuron_classification` (M1.1 A Single Neuron That Classifies)

| Field | Value |
| :--- | :--- |
| Task id | `m01_01_neuron_classification` |
| Notebook | `01_learning/m01_01_neuron_classification.ipynb` |
| Module / source | M1 · Learning from data / `dl`, printed p. 2–19 · PDF p. 32–49 (matches `page_start/page_end = 32/49`, `printed_pages = "2-19"`) |
| Author | `author-wf3-m01_01_neuron_classification` (attempt 1) |
| QA agent | `qa-wf3-m01_01_neuron_classification` (fresh: `author_history[-1] != qa_agent`) |
| Claimed | 2026-12-12T09:28:27Z |
| Reviewed | 2026-12-12T09:33Z |
| Verdict | **VERDICT: PASS — 10/10 rubric points; every gotcha and behavioural claim reproduces** |
| Execution runtime | **8.4 s** first run / **7.8 s** second run reported by `nb_tool execute` (`--device cpu --timeout 60`); wall clock **9.49 s** / **9.14 s** |
| Determinism | Two full executions → byte-identical `read-outputs` (`sha256 E4CAF1B6…D198E84ADD`) |
| Transition | `in_review → ready_to_integrate`, QA duration **334 s** |

---

## 1. Ten-point QA rubric table

| # | Rubric point | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → `PASS 01_learning\m01_01_neuron_classification.ipynb (kernel=llm-reasoning-lab, code=25, cells=63)`. Raw JSON reads as `nbformat 4.5`; all 63 cells carry an `id`; 25/25 code cells executed (`executed_code_cells: 25`). |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s (`requires_fast_demo: false`, measured anyway) | **PASS** | `execute --device cpu --timeout 60` → `EXECUTED … in 8.4s` (wall 9.49 s); second run `in 7.8s` (wall 9.14 s). `tracebacks: 0`; no `error`/`stderr` outputs. The four deliberate failures are caught and printed as text: `RuntimeError` from `.backward()` on the step output [23], `ValueError` label-shape trap [6]/[33] (prose), in-place leaf `RuntimeError` [36], and the frozen-order demo [35]. |
| 3 | Every `required_lessons` present, full incremental depth, no rushed tail, no stub markers, no >40-line code wall | **PASS** | Exact headings: `## 1.1 A neuron as a weighted vote` [2], `## 1.2 From logits to probabilities with the sigmoid` [14], `## 1.3 Loss, gradients, and the first learning step` [28], `## 1.4 Activation functions and decision boundaries` [41]. Markdown **8503** words (floor 1600 for 4 lessons; 7741 with code fences stripped). Per-lesson prose **1571 / 1365 / 1624 / 2324** and lesson intros **368 / 284 / 420 / 348** words (floor 120 each) — the tail lesson is the **largest**, not rushed. Code cycles per lesson **4 / 4 / 4 / 8** (floor 2). Longest code cell **25 lines** [49] (front of the 5–25 target, far below the 40 ceiling); longest non-listed cell 21. `stub_markers: []`. |
| 4 | Every `owned_gap_apis` has a toy-tensor JIT micro-lesson before production use; every `referenced_gap_apis` reminder + working link | **PASS** | 4/4 owned APIs taught JIT first: `logits` — md [15] + 4-line toy [16] + walkthrough [17], before first chapter use; `torch.sigmoid` — md [18] + 5-line toy [19] (prints shape/dtype/`tie (z=0): 0.5`) + [20], before production use [34]; `F.binary_cross_entropy` — md [29] + 7-line toy [30] (mean/sum/two `-log p` arms) + [31], before use [32]; `decision boundary` — md [42] + 12-line toy [43] (slope/intercept/norm/distance) + [44], before use [49]–[52]. Each toy cell prints shape/dtype/device. 3/3 referenced APIs have a reminder **and** a resolving relative link: `torch.tensor` [0]/[2] → `../part0_pytorch_foundations/02_tensors.ipynb`, `nn.Linear` [0]/[28] → `05_neural_networks.ipynb`, `.backward` [0]/[28] → `04_autograd.ipynb`. |
| 5 | Every non-starter code cell followed by an accurate line-by-line walkthrough, cited shapes/numbers match stdout, concrete gotcha that **reproduces** | **PASS** | 24 fenced output-quote blocks; the 20 executed-path blocks contain **0 mismatched lines** against refreshed stdout; the 8 lines belonging to the four unexecuted starter solutions ([13], [27], [40], [59]) were each re-executed by QA and reproduce **exactly** (§3, §4). **19 `> **Watch out:**` callouts** ([4], [6], [8], [10], [20], [22], [24], [31], [33], [35], [37], [44], [46], [48], [50], [52], [54], [56], [61]) — **19/19 reproduce** on `torch 2.15.0+cpu` (§3). Every lesson carries 4 / 3 / 4 / 8 callouts. Setup [1] is the only non-starter code cell without a dedicated quoted-output walkthrough (its three printed lines are self-describing); see advisory 2. |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + exactly 1 starter cell + collapsible `<details>` solution | **PASS** | 1.1: Key Takeaway + `Try it yourself` [11] → `# Your code here` [12] → `<details>` [13]. 1.2: [25] → [26] → [27]. 1.3: [38] → [39] → [40]. 1.4: [57] → [58] → [59]. The wrap-up adds a fifth `<details>` block [62] with two book-inspired exercises. `starter_code_cells: 4` (exactly one per lesson), `details_blocks: 5` (4 lessons + wrap-up exercises), 4/4 `Try it yourself` present. |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX, all links resolve | **PASS** | Originality vs PDF pp. 32–49: **0 shared 8-word shingles** (7581 notebook vs 4733 PDF shingles) and **0 verbatim 12-word runs**; no copied sentence, caption, or exercise wording. ASCII diagrams: 4, at least one per lesson — activation-potential flow [2] (8 lines), sigmoid S-curve/threshold [14] (5), training-iteration loop [28] (6), boundary-side lattice + slope/intercept/distance [41] (13, two diagrams). LaTeX: 10 `$$` delimiters (even, 5 display equations), **0 cells with an odd single-`$` count**. Links: 7/7 authored relative links resolve (`02_tensors`, `04_autograd`, `05_neural_networks`, plus in-text repeats); [62]'s forward link to `m01_02_mlp_multiclass.ipynb` is not yet on disk but its path matches `tasks/items/m01_02_mlp_multiclass.json` and `seed_manifest.json` — the accepted planned-forward-link pattern (advisory 4). No duplicate prose: 0 repeated sentences ≥60 chars, 0 duplicate Markdown cells, 0 duplicate code cells, no markdown pair with Jaccard > 0.55. |
| 8 | Artifact I/O via `get_artifacts_dir()`; device via `get_device()`; `FAST_DEMO` + faithful `else:` when required | **PASS** | Setup [1]: `set_seed(123)`, `DEVICE = get_device()`, prints `torch: 2.15.0+cpu`, `device: cpu`, `fixture dir: artifacts/fixtures/m01_neuron`; re-seeds at [34], [49], [55]. All file I/O goes through `DATA_DIR = get_artifacts_dir("fixtures/m01_neuron")` [1], [3], [5], [49]; scans find **no** absolute paths, `sys.path`, `os.chdir`, `.cuda()`, bare `except:`, or network calls. `requires_fast_demo: false`, so no `FAST_DEMO`/`else:` branch is owed; the 12-row/16-row CSV fixtures are deterministic (no RNG) and need no downloads. |
| 9 | Strict file ownership; promoted module/test (if any) matches `INTERFACES.md`, ruff + pytest, inline agreement | **PASS** | `promoted_module: null`, `test_file: null` → **no** ruff/pytest/library-check pair owed. Only `01_learning/m01_01_neuron_classification.ipynb` is owned and is the only task file touched (its mtime is QA's own re-execution refresh); `src/`, `tests/`, `__init__.py`, and sibling `01_learning/` notebooks untouched. The wrap-up closes the hand-rolled-vs-library loop without a promoted module: [60] rebuilds `nn.Linear(2,1)` from the trained `w2`/`b2` and [61] reports `allclose: True`, `max absolute difference: 0.0`. |
| 10 | `./books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes predate the author claim (09:04:31Z = 14:34 IST): `b1` 2026-12-11 19:12:21, `b2` 19:12:22, `dl` 2026-12-12 13:13:14. Governance predates too: `AGENTS.md` 13:22:02, `CURRICULUM.md` 13:21:24, `pyproject.toml`/`uv.lock` 13:22:06, `INTERFACES.md` 13:23:29, `STYLE_GUIDE.md` 13:41:34, `task_ctl.py` 13:21:40, `nb_tool.py` 13:34:52. `artifacts/tmp/m01_01_neuron_classification/` **absent** (`artifacts/tmp/` holds only another wave's `p0_08_save_load`). `tasks/requests/` empty. Fixture dir holds only the two notebook-written CSVs (`data_class_1d_clean.csv` 98 B, `data_class_2d_clean.csv` 201 B) — no author scratch left behind. |

**Result: 10/10 PASS → VERDICT: PASS.**

---

## 2. Mechanical checks (verbatim)

```text
$ uv run python scripts/nb_tool.py execute 01_learning/m01_01_neuron_classification.ipynb --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\01_learning\m01_01_neuron_classification.ipynb in 8.4s (device=cpu, timeout/cell=60s)
# wall clock (Stopwatch around the command, includes uv startup): 9.49 s  [exit 0]

$ uv run python scripts/nb_tool.py execute 01_learning/m01_01_neuron_classification.ipynb --device cpu --timeout 60   # replay
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\01_learning\m01_01_neuron_classification.ipynb in 7.8s (device=cpu, timeout/cell=60s)
# wall clock: 9.14 s  [exit 0]

$ uv run python scripts/nb_tool.py validate 01_learning/m01_01_neuron_classification.ipynb --require-executed
PASS 01_learning\m01_01_neuron_classification.ipynb (kernel=llm-reasoning-lab, code=25, cells=63)
```

`nb_tool stats --json`:

```json
{
  "total_cells": 63,
  "markdown_cells": 38,
  "code_cells": 25,
  "markdown_words": 8503,
  "avg_words_nontrivial_markdown": 223.8,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 25,
  "tracebacks": 0,
  "has_fast_demo": false,
  "stub_markers": [],
  "path": "01_learning\\m01_01_neuron_classification.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

`ruff` / `pytest`: **N/A** — `promoted_module: null`, `test_file: null`.

---

## 3. Gotcha / behavioural-claim re-run register (all claims re-executed)

Every `> **Watch out:**` callout and every failure/behaviour claim was re-executed from
scratch against the notebook's own fixtures (`artifacts/fixtures/m01_neuron/`) with
`torch 2.15.0+cpu` on this CPU-only host.

| # | Cell | Claim | Re-run measurement | Result |
| ---: | ---: | :--- | :--- | :--- |
| 1 | 4 | CSV written without `newline=""` doubles line endings: 34 B / 8 lines instead of 30 B / 4 lines, first six lines `['x0,y','','-1.4,0','','-1.1,0','']` | correct `30 B, 4 lines`; broken `34 B, 8 lines`; lines exactly `['x0,y', '', '-1.4,0', '', '-1.1,0', '']` | **REPRODUCES** |
| 2 | 6 | `data[:, -1]` gives `(12,)` and BCE raises the quoted `ValueError` | label shape `(12,)`; raised `ValueError: Using a target size (torch.Size([12])) that is different to the input size (torch.Size([12, 1])) is deprecated. Please ensure they have the same size.` | **REPRODUCES** (wording exact) |
| 3 | 8 | forgetting `dim=1` totals the whole tensor to `0.6499997973442078` and votes once | `repr` = `0.6499997973442078`; `(total>0)` scalar `1`; correct per-row `[1.2, -1.55, 1.4]` | **REPRODUCES** |
| 4 | 10 | with `b = 0` no weight can separate the data; best is 10/12 | brute-force `w ∈ [-5,5]` step 0.01: best accuracy `0.8333333134651184` (= 10/12), never 1.0 | **REPRODUCES** |
| 5 | 20 | `torch.sigmoid` silently promotes ints and returns float32 | `tensor([1, 2])` → `tensor([0.7311, 0.8808])`, `dtype=torch.float32`, no error/warning | **REPRODUCES** |
| 6 | 22 | at the tie `> 0.5` ≠ `>= 0.5`; step `(0 > 0)` is False | `(sigmoid(0) > 0.5)` False, `(>= 0.5)` True, `(0 > 0)` False | **REPRODUCES** |
| 7 | 24 | sigmoid slope equals `p(1-p)` at all four quoted points | `2.500000e-01`, `1.049936e-01`, `6.648033e-03`, `4.541668e-05` — each identical to `p(1-p)` | **REPRODUCES** (all 4) |
| 8 | 31 | BCE on out-of-range input raises `all elements of input should be between 0 and 1` | `RuntimeError: all elements of input should be between 0 and 1` | **REPRODUCES** |
| 9 | 31 | in-range logit `0.2` silently mis-scores: `0.2231435477733612` vs correct `0.7981387972831726` (`sigmoid(0.2) = 0.549834`) | `BCE(0.2, 0.0) = 0.2231435477733612`; `sigmoid(0.2) = 0.5498339533805847` (= `0.549834` to 6 dp); `BCE(sigmoid(0.2), 0.0) = 0.7981387972831726` | **REPRODUCES** |
| 10 | 31 | integer targets give `Found dtype Long but expected Float` | `RuntimeError: Found dtype Long but expected Float` | **REPRODUCES** |
| 11 | 35 | moving `zero_grad` after `backward` freezes the run: step 0 and step 300 both `loss=0.842006 w=-0.407776 b=0.033125` | 400-step run prints identical line at steps **0, 100, 200, 300** — parameters never move, no error | **REPRODUCES** |
| 12 | 36/37 | two `backward()` passes without `zero_grad` accumulate: `-0.425212` → `-0.850425` | `pass 0 grad=-0.425212`, `pass 1 grad=-0.850425`, same loss both times | **REPRODUCES** |
| 13 | 37 | in-place leaf update raises `a leaf Variable that requires grad is being used in an in-place operation.`; safe update gives `0.5425212383270264` | exact message; `with torch.no_grad()` value `0.5425212383270264` | **REPRODUCES** (wording exact) |
| 14 | 37 | the tempting `w = w - lr * w.grad` "fix" dies on iteration 2 with `unsupported operand type(s) for *: 'float' and 'NoneType'` | after iter 1 `grad_fn=SubBackward0`, `grad=None`; iter 2 → `TypeError: unsupported operand type(s) for *: 'float' and 'NoneType'` | **REPRODUCES** (wording exact) |
| 15 | 44 | positive slope yet class 1 sits *below* the line; line values `1.7000000476837158` at `x0=1.0` and `-0.550000011920929` at `x0=-0.5` | exact values reproduced; logits `[1.2, -1.55, 1.4, -1.2]` | **REPRODUCES** |
| 16 | 46 | scaling `(w,b)` by 2 keeps the boundary and predictions but inflates probabilities; `|b|/‖w‖` unchanged | `same side: True`; probs `[0.7685,…,0.2315]` → `[0.9168,…,0.0832]`; distance `0.11094003915786743` before **and** after | **REPRODUCES** |
| 17 | 48 | `relu` grad at `-1.5` is `0.0`, `leaky_relu(negative_slope=0.1)` grad is `0.10000000149011612` | both exact | **REPRODUCES** |
| 18 | 54 | sweep size: `226981` candidates ×4 ≈ "about a million"; at 201 per axis ≈ `32` million | `61**3 = 226981`, ×4 = `907924`; `201**3 = 8120601`, ×4 = `32482404`; sweep max `0.75`, values `[0.25, 0.5, 0.75]` | **REPRODUCES** |
| 19 | 56 | 20000 steps end at the same plateau: `loss 0.6931471824645996`, weights `-1.2665987014770508e-07`, probs all `0.5` | 20000-step run: identical loss, weights, bias `8.195638656616211e-08`, probs `[0.5, 0.5, 0.5, 0.5]` | **REPRODUCES** |
| 20 | 56 (prose) | the XOR gradient at `w = 0, b = 0` is exactly zero, so training stops there | `grad wrt w = [[0.0, 0.0]]`, `grad wrt b = [0.0]`, loss `0.6931471824645996` | **REPRODUCES** |
| 21 | 61 | dropping `.squeeze(-1)` broadcasts to `(16,16)`, `allclose` False, max diff `34.90612030029297` | shapes `(16,)`, `(16,1)` → `(16,16)`; `allclose False`; max abs diff `34.90612030029297`; squeezed: `True` / `0.0` | **REPRODUCES** |
| 22 | 62 Ex. A | normalising `w2`, `b2` leaves predictions identical, norm `8.371307373046875` → `1.0` | `norm before: 8.371307373046875`, `norm after: 1.0`, `predictions identical: True` | **REPRODUCES** |
| 23 | 62 Ex. B | lr sweep: `0.01 → loss=0.458280 acc=0.9166666865348816`, `0.5 → 0.071593 acc=1.0`, `5.0 → 0.017225 acc=1.0` | all three lines match to the last digit | **REPRODUCES** |
| 24 | 13 | solution expected output `[0, 1, 1, 1]` | raw totals `[-0.5, 0.5, 1.5, 0.5]` → `[0, 1, 1, 1]` | **REPRODUCES** |
| 25 | 27 | solution expected `[0.5, 0.7310585975646973, 0.2689414322376251]` and `[1.0, 1.0, 1.0]` | exact | **REPRODUCES** |
| 26 | 40 | solution expected `confident: 0.010050331242382526`, `hedged: 0.6931471824645996` | exact | **REPRODUCES** |
| 27 | 59 | solution expected `slope: -0.6666666865348816`, `intercept: 0.3333333432674408`, `distance: 0.2773500978946686` | exact (float32 `1/√13`) | **REPRODUCES** |

**19 `Watch out` callouts + 8 behavioural/solution claims: 27/27 reproduce. Zero non-reproducing claims.**

---

## 4. Quoted-number cross-check (≥8 required)

Programmatic comparison of every fenced ```` ```text ```` output quote against refreshed
stdout (ASCII-diagram blocks excluded):

- 24 output-quote blocks; the **20 executed-path blocks contain 0 mismatched lines**.
- The 8 remaining quoted lines are the expected outputs of the four unexecuted starter
  solutions ([13], [27], [40], [59]) plus the two wrap-up exercises [62]; all were
  re-executed by QA and reproduce exactly (rows 22–27 above).
- 36 hard-coded numeric tokens were checked against refreshed stdout: **30 appear
  verbatim**; the other 6 occur only inside `Watch out` prose or `<details>` expected
  output (`0.6499997973442078` [8], `34.90612030029297` [61],
  `0.10000000149011612` [48], `0.2231435477733612` [31], `0.458280` / `0.017225` [62])
  and each was **reproduced by direct re-execution** (§3 rows 3, 21, 17, 9, 23).

Spot examples (markdown → stdout cell): [4] `rows: 12` / `bytes: 98` / headers → [3];
[6] shapes `(12, 1)` and `positives: 4 of 12` → [5]; [10] `accuracy: 0.8333333134651184`
and `misread points` → [9]; [17] `signs: [0, 0, 0, 1, 1]` → [16]; [20]
`sigmoid: [0.1192, …, 0.8808]` → [19]; [22] `distance to 0.5` row → [21]; [24] four
sigmoid gradients → [23]; [31] `loss (sum): 1.7147984504699707` → [30]; [33] logit/prob/
loss/grads → [32]; [35] all five step lines + `decision threshold x0 = 0.3737396001815796`
→ [34]; [37] both deliberate-failure outputs → [36]; [44] slope/intercept/norm/distance →
[43]; [46] doubled probabilities → [45]; [48] activation rows + dtypes → [47]; [50]
2D loss/weights/boundary → [49]; [52] `disagreements: 2 of 49` → [51]; [54] `0.75` and
`[0.25, 0.5, 0.75]` → [53]; [56] `0.6931471824645996`, `-1.2665987014770508e-07`,
`accuracy: 0.5` → [55]; [61] the equivalence block → [60].

---

## 5. PDF fidelity and originality (narrow slice)

`inspect_pdf.py pages dl --start 32 --end 49` (PDF p. 32 footer reads "2 Chapter 1", so
physical 32–49 = printed 2–19, correct per the task manifest). The slice covers
*Classifying Data with a Single Neuron*: `p = w · x + b` with bias, `y = H(p)`,
`data_class_1d_clean.csv` / `data_class_2d_clean.csv`, Listings 1-1 … 1-22, bias-as-another-
dimension, weight regularisation, and the activation-function survey, plus exercises 1-1 … 1-15.

Coverage and fidelity:

- **Neuron definition and step rule** (p. 32–33): notebook 1.1 [2] teaches `p = w·x + b`
  and the Heaviside rule; the notebook's `> 0` → 1 convention is *identical* to the book's
  "y = 0 if p ≤ 0, y = 1 if p > 0" — verified in the executed votes [7], [9], [47].
- **1D CSV loader** (Listing 1-1, p. 33–34): the notebook's fixture keeps the exact
  filename, header convention (features then label) and loader path, synthesised
  deterministically under `get_artifacts_dir()` per the offline-fixture rule [3]–[6].
- **Multi-input loader** (Listing 1-10, p. 42): the notebook's `load_data` returns features
  `data[:, :-1]` and a label column kept 2-D as `data[:, -1:]` → `(n, 1)`, exactly the
  book's reshape convention; verified shapes `(12,1)/(16,1)` [5], [49].
- **Perceptron update and learning rate** (p. 37–38, Note after Listing 1-9, exercise 1-3):
  modernised into the sigmoid + BCE + autograd rhythm of 1.3, with the learning-rate
  trade-off preserved as wrap-up exercise B [62] (measured: `0.01` dawdles at 0.458280,
  `0.5` converges to 0.071593, `5.0` reaches 0.017225 with much larger weights).
- **2D neuron and decision boundary** (Listing 1-13, p. 44: slope `-w[0]/w[1]`): lesson 1.4
  [41]–[52] derive slope, intercept and perpendicular distance and measure a learned line
  `x1 = 0.6837601661682129·x0 + 0.26525208353996277` [49], correctly **not** the generating
  line `0.8·x0 + 0.2` (callout [50]).
- **Bias as another dimension** (p. 47): demonstrated by the origin-locked failure [10]
  (best 10/12) and the trained threshold `0.3737396001815796` [34].
- **Weight regularisation** (Listings 1-22, p. 48–49): wrap-up exercise A [62] normalises
  `w2`, `b2`; predictions unchanged, norm `1.0`, probabilities inflated — the same point
  the book makes about runaway weight magnitudes.
- **Activation functions** (p. 49): the notebook's table [47] covers exactly the book's five
  (sigmoid, tanh, linear, ReLU, leaky ReLU) plus the step it replaces.
- **Non-convex limits** (p. 40–41, exercises 1-11): replaced by an XOR experiment
  [53]–[56] that *proves* the straight-line ceiling (`0.75`, only `[0.25, 0.5, 0.75]`) and
  the `ln 2` plateau — a fresh, stronger demonstration of the book's claim that one neuron
  cannot handle non-convex data.

Originality: **0 shared 8-word shingles** (7581 notebook vs 4733 PDF shingles) and **0
verbatim 12-word runs**; exercise wording is freshly written (the two book-inspired ones are
labelled as such); the only shared API-call text is the mandated one-liners in the [0] API
table.

---

## 6. Anatomy / gap-API / artifact audit (summary)

- Lessons at [2], [14], [28], [41] with multi-cycle Markdown→Code→Markdown rhythm
  (4 / 4 / 4 / 8 code cells); every substantive code cell is followed by a walkthrough that
  quotes the executed output and reads it line by line.
- Per lesson: 1 Key Takeaway + 1 `Try it yourself` + exactly 1 `# Your code here` starter +
  1 `<details>` solution ([11]/[12]/[13], [25]/[26]/[27], [38]/[39]/[40], [57]/[58]/[59]);
  plus the wrap-up exercises block [62].
- 19 `Watch out` callouts across the four lessons (4 / 3 / 4 / 8) — all specific to the code
  just shown, none generic.
- Gap APIs: 4/4 JIT micro-lessons precede first production use; 3/3 referenced APIs carry a
  one-sentence reminder and a resolving relative link.
- Artifact I/O: reads and writes only under `get_artifacts_dir("fixtures/m01_neuron")`;
  two deterministic CSVs (98 B / 201 B); no absolute paths, no `os.chdir`, no `sys.path`.
- Reproducibility: `set_seed(123)` at [1], [34], [49], [55]; two complete executions
  produced byte-identical outputs, including the `nn.Linear` initialization
  `w=-0.407776 b=0.033125` and both training runs.
- Hygiene: zero stub markers, zero bare `except`, zero hard-coded `.cuda()`, zero network
  calls, no duplicate Markdown/code cells.

---

## 7. Advisory observations (non-blocking — none affects the verdict)

1. **Cell [17] is the only substantive walkthrough without a `Watch out` callout**
   (the `logits` JIT toy walkthrough). The per-lesson floor is comfortably met
   (4 / 3 / 4 / 8 such callouts) and the `logits`-adjacent trap — integer logits silently
   promoting to `float32` — is already demonstrated and quoted at [20], so nothing is
   unverified; adding one line at [17] would make the rhythm uniform.
2. **Setup cell [1]'s three printed lines are not quoted in a following walkthrough.**
   They are self-describing (`torch: 2.15.0+cpu`, `device: cpu`, fixture path) and the
   cell is the setup cell rather than a lesson cycle; this matches prior QA precedent.
3. **`DEVICE` is resolved and printed but no tensor is moved with `.to(DEVICE)`** — every
   fixture and model is CPU-default. That is correct on this CPU-only host and for a
   deterministic CSV fixture; if this page is later ported to an accelerator, cells
   [5], [34], [49], [55] would need `device=DEVICE`. Not owed by the spec today.
4. **[62]'s next-notebook link `m01_02_mlp_multiclass.ipynb` is not yet on disk** because
   `m01_02_mlp_multiclass` is still `queued`. The path matches
   `tasks/items/m01_02_mlp_multiclass.json` (`01_learning/m01_02_mlp_multiclass.ipynb`)
   and `tasks/meta/seed_manifest.json` — the accepted planned-forward-link pattern
   (p0_01 / p0_07 / p0_08 reviews ruled the same way). No action.
5. Mild `simply` (3 occurrences at [6], [13], [35]) and `just` uses are descriptive
   ("simply reports", "not just more accurate", "just above"), not dismissive filler of
   the "simply do X" kind; no rewrite required.

---

## 8. Verdict

**VERDICT: PASS** — all 10 rubric points pass, all 19 `Watch out` gotchas and all 8
behavioural/solution claims reproduce exactly on `torch 2.15.0+cpu`, every executed-path
quoted number matches refreshed stdout, execution is 8.4 s / 7.8 s (well under 60 s) and
byte-deterministic across two runs, prose is original against the PDF slice, and ownership
and scratch hygiene are clean.

Transitioned `in_review → ready_to_integrate` with this report,
`--verified-cmd "qa execute+validate+rubric"`, duration **334 s**.

---

## M0-removal migration (2026-12-15)

**Verdict: PASS.** Independent QA `qa-m0-content` (did not author these edits) re-verified the M0-removal migration; task state remains `done` (no `task_ctl` transition). QA edited no notebook prose/code, `src/`, `tests/` or governance; the notebook was only re-executed to refresh outputs.

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Backup integrity vs `artifacts/archive/pre_m0_removal_backup.zip` | **PASS** | 63 → 94 cells. All **25 pre-existing code cells** have identical source and identical concatenated output text. New cells are exactly lesson 1.0 `[2]`–`[23]` (22 cells) and the §1.3 JIT block `[56]`–`[64]` (9 cells); new code cells `[4],[7],[10],[13],[16],[19],[22],[57],[60],[63]`. Markdown edits only `[0]` (header), `[24]`, `[50]`, `[66]`, `[93]` (citations/wrap-up). |
| Required lessons | **PASS** | Exact headings: `## 1.0 Tensors, computation graphs, and gradients` [2], `## 1.1 A neuron as a weighted vote` [24], `## 1.2 From logits to probabilities with the sigmoid` [36], `## 1.3 Loss, gradients, and the first learning step` [50], `## 1.4 Activation functions and decision boundaries` [72]; existing 1.1–1.4 code and outputs preserved. |
| First-notebook header + 25-API table | **PASS** | Prerequisites says **"No prior PyTorch experience needed."** with no prerequisite links; "New PyTorch features unlocked here" has 25 rows covering all 25 `owned_gap_apis` (0 missing); "Previously learned features used" lists only the four `from_scratch_lib.common` helpers (`set_seed`, `get_device`, `show_tensor`, `get_artifacts_dir`). |
| JIT micro-lessons before production use | **PASS** | §1.0 toys + walkthroughs: helpers/`torch.tensor` [4]/[5]; `torch.zeros`/`randn`/`arange`/`set_seed` [7]/[8]; `.view`/`.reshape`/`.long` [10]/[11]; `@`/`.matmul`/broadcast/`.sum`/`.mean` [13]/[14]; graph/`requires_grad`/`.backward`/`.grad` [16]/[17]; `.detach`/`torch.no_grad` [19]/[20]. §1.3 JIT `nn.Linear` [56]–[58], `.parameters()`/`.numel()` [59]–[61], `torch.optim.SGD`/`.zero_grad()`/`.step()` [62]–[64], all before the 400-step loop [65]. (`numel()` is also introduced at [4]/[5] before its first lesson-1.1 use [27].) |
| Referenced gap APIs | **PASS** | `referenced_gap_apis: []`; no reminder/link owed. |
| Quoted outputs, gotchas, solutions | **PASS** | Fresh replay of all 35 code cells: **0 stdout mismatches**. **29 output-quote blocks / 178 lines** match the immediately preceding code cell's stdout exactly (6 ASCII-diagram blocks excluded); **7/7** expected-output blocks (16 lines; 5 lesson solutions + 2 wrap-up exercises) re-executed exactly. **9 new `Watch out`** callouts verified (cell output or direct re-run: dtype/int-gradient error [5], re-seeding [8], `.view` stride [11], broadcast `210.9375` [14], second-backward + `retain_graph` accumulation `4→8` [17], leaf in-place [20], `addmm` rank-1 [58], exhausted `.parameters()` `ValueError: optimizer got an empty parameter list` [61], `.grad` after `zero_grad` `AttributeError: 'NoneType' object has no attribute 'item'` [64]). The gotcha in the edited walkthrough [66] re-ran identically (`step 0/100/200/300` all `0.842006 / -0.407776 / 0.033125`); the other 18 prior callouts remain in cells with unchanged source/output and prior PASS evidence. |
| Depth floors + Enki rhythm | **PASS** | `stats`: 94 cells (59 md / 35 code), markdown words **14,508** (`13,094` fences stripped; 5-lesson floor 2,000), `details_blocks: 6`, `starter_code_cells: 5`, `tracebacks: 0`, `stub_markers: []`. Per lesson (md words / non-starter code / `Watch out`): 1.0 3,792/6/6; 1.1 1,536/4/4; 1.2 1,341/4/3; 1.3 2,909/7/7; 1.4 2,264/8/8. Every lesson has Key takeaway + Try it yourself + exactly 1 starter + `<details>`; 6 ASCII diagrams (≥1 per lesson, ≥3 total); longest code cell **25 lines** [16]; no duplicate cells. |
| Execution / validation | **PASS** | `execute --device cpu --timeout 60` → **8.0 s** in-tool (wall 9.22 s, exit 0); `validate --require-executed` → `PASS … (kernel=llm-reasoning-lab, code=35, cells=94)`; `read-outputs` exit 0; notebook JSON `nbformat 4.5`, 94/94 unique ids, execution counts 1–35, 0 error outputs. |
| Banned refs / links / course check | **PASS** | 0 occurrences of `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0`, or stale old lesson citations; **1/1** relative link resolves (`m01_02_mlp_multiclass.ipynb` at [93]); `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`. |
| Ownership / hygiene | **PASS** | `books/` mtimes unchanged (2026-12-11/12); `src/`, `tests/` unchanged since 2026-12-12; only owned notebook outputs refreshed (execution metadata/chunking; all output text byte-identical); `artifacts/tmp/m01_01_neuron_classification/` absent; fixture dir holds only the two notebook-written CSVs; no scratch/requests artifacts. |

**Runtime / cells checked.** 8.0 s in-tool (wall 9.22 s); 94 cells total, 35 code cells replayed, 7 solution snippets, 29 output-quote blocks / 178 lines, 9 new + 1 changed `Watch out` callouts, 6 ASCII diagram blocks.
**Findings.** None blocking.
