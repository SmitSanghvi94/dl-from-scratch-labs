# QA Review — `m01_03_regression_batches` (M1.3 Regression, Batches, and Data Splits)

| Field | Value |
| :--- | :--- |
| Task id | `m01_03_regression_batches` |
| Notebook | `01_learning/m01_03_regression_batches.ipynb` |
| Module / source | M1 · Learning from data / `dl`, printed p. 52–94 · PDF p. 82–124 (matches `page_start/page_end = 82/124`, `printed_pages = "52-94"`) |
| Author | `author-wf6-m01_03_regression_batches` (attempt 2; previous QA fail on attempt 1) |
| QA agent | `qa-wf6-m01_03_regression_batches` (fresh: `author_history[-1] != qa_agent`) |
| Claimed | 2026-12-12T11:18:16Z (status `review → in_review`) |
| Reviewed | 2026-12-12T11:25Z |
| Verdict | **VERDICT: PASS — 10/10 rubric points** (4 advisories, all non-blocking; see §8) |
| Execution runtime | **11.7 s** reported by `nb_tool execute --device cpu --timeout 60`; wall clock **12.98 s** (includes `uv` startup) |
| Determinism | Full replay of all 20 code cells in one fresh interpreter: **20/20 stdout blocks byte-identical** to stored outputs |
| Transition | `in_review → ready_to_integrate`, QA duration **470 s** |

---

## 1. Ten-point QA rubric table

| # | Rubric point | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → `PASS 01_learning\m01_03_regression_batches.ipynb (kernel=llm-reasoning-lab, code=20, cells=52)`. Raw metadata: `nbformat 4.5`, `kernelspec.name = "llm-reasoning-lab"`, `language_info = python`, 52 cells (32 Markdown / 20 code), `executed_code_cells: 20`/20, `tracebacks: 0`. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | `execute --device cpu --timeout 60` → `EXECUTED … in 11.7s (device=cpu, timeout/cell=60s)`, exit 0, wall 12.98 s. No traceback, no error/stderr output in any cell; full replay reproduced every stdout block byte-for-byte ([1]–[49]). `requires_fast_demo: false`, so no FAST_DEMO branch is owed; runtime measured anyway. |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stub markers, no >40-line code wall | **PASS** | Exact headings: `## 2.1 Regression with a single neuron` [2], `## 2.2 Nonlinear regression with hidden layers` [15], `## 2.3 Mini-batches and stochastic gradient descent` [25], `## 2.4 Train, validation, and test splits` [36] — all four task strings verbatim. Prose per lesson **2,796 / 1,878 / 2,493 / 3,640** words (floor 120 per concept; whole notebook 10,773); lesson intros 421 / 424 / 422 / 481 words. Non-starter Markdown→Code→Markdown cycles **4 / 3 / 3 / 5** (floor 2); the tail lesson is the **largest**, not rushed. Longest code cell **34 lines** [44] (40-line ceiling); `starter_code_cells: 4`, `stub_markers: []`. |
| 4 | Every `owned_gap_apis` has a toy-tensor JIT micro-lesson before production use; every `referenced_gap_apis` reminder + working link | **PASS** | Owned **3/3** taught JIT first: `F.mse_loss` — md [5] + 11-line toy [6] (prints `(3,1)`/`float32`/`cpu`, mean vs sum) + walkthrough [7], **before** first production use [8]; mini-batches — md [26] + 11-line toy [27] (`(10,2)` slices, seeded `randperm`) + walkthrough [28], before use [29]/[31]; train/validation/test split — md [37] + 10-row toy split [38] + walkthrough [39], before use [42]–[46]. Referenced **3/3** have a reminder **and** a resolving link: `torch.optim.SGD` [0]/[9] → `../part0_pytorch_foundations/07_training_loop.ipynb`; `.backward` [0]/[9] → `../part0_pytorch_foundations/04_autograd.ipynb`; `DataLoader` [0]/[26] → `../part0_pytorch_foundations/06_data_loaders.ipynb` (all three targets exist on disk). |
| 5 | Every non-starter code cell followed by an accurate line-by-line walkthrough, cited shapes/numbers match stdout, concrete gotcha that **reproduces** | **PASS** | 15 walkthrough cells ([4],[7],[9],[11],[17],[19],[21],[28],[30],[32],[39],[41],[43],[45],[47]) ↔ exactly the 15 `> **Watch out:**` cells. Machine comparison of every fenced ```text output block to refreshed stdout: **95/95 quoted lines matched, 0 mismatched**. Every one of the **16** gotcha assertions was re-run on `torch 2.15.0+cpu` (§4): **16/16 reproduce** (the `[30]` one reproduces on natural-order batches; see advisory A1). The four accuracy defects from the attempt-1 review are **fixed and verified** (§3). Starter solutions re-executed: [14],[24],[35],[50],[51] expected blocks all match (§5). |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + exactly 1 starter cell + collapsible `<details>` solution | **PASS** | 2.1: `### Key takeaway` + `### Try it yourself` [12] → `# Your code here` starter [13] → `<details>` [14]. 2.2: [22] → [23] → [24]. 2.3: [33] → [34] → [35]. 2.4: [48] → [49] → [50]. `Try it yourself: 4/4`, `starter_code_cells: 4` (exactly one per lesson), `details_blocks: 5` (4 lesson solutions + wrap-up "Book-inspired exercises" [51]). |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | Originality vs PDF pp. 82–124 (§7): **0 shared 8-, 10-, 12- and 16-word shingles** (11,520 notebook Markdown tokens vs 13,778 PDF tokens) — no copied sentence, caption, or exercise. ASCII diagrams: **4**, one per lesson — MSE/SGD loop [2], two-layer ridge stack [15], epoch/batch grid [25], 70/15/15 split [36]. LaTeX: 6 `$$` delimiters (3 display equations) and 76 single `$`, **0 unbalanced cells**. Links: 9 authored relative links, **8 resolve**; [51]'s forward link `../02_training/m02_01_optimizers.ipynb` is a planned forward link — advisory A4, not a failure. Duplicates: 0 duplicate Markdown cells, 0 repeated >120-char paragraphs inside the notebook, and 0 duplicate Markdown cells or shared long paragraphs against the 11 sibling notebooks in `01_learning/` and `part0_pytorch_foundations/`. |
| 8 | Artifact I/O via `get_artifacts_dir()`; device via `get_device()`; `FAST_DEMO` + faithful `else:` when required | **PASS** | Setup [1]: `set_seed(123)`, `DEVICE = get_device()`, prints `torch: 2.15.0+cpu` and `device: cpu`, `fixture dir: artifacts/fixtures/m01_regression`; re-seeds at [8], [10], [18], [44]. All file I/O through `DATA_DIR = get_artifacts_dir("fixtures/m01_regression")` ([1]/[3]/[16]/[40]); scan finds **no** absolute paths, `sys.path`, `os.chdir`, `.cuda()`, bare `except:`, `pip install`, `requests`/`urllib`/`hf_hub_download` or any network call. `requires_fast_demo: false` (`has_fast_demo: false`, same ruling as passed siblings `m01_01`/`m01_02`): the notebook is a deterministic synthetic-fixture lesson that finishes in 11.7 s with **no downloads**, so no `FAST_DEMO`/`else:` pair is owed. The three synthetic CSVs (`data_reg_1d_clean.csv`, `data_reg_2d_nonlinear.csv`, `data_reg_2d_noisy.csv`) keep the book's real format (`x0,y` / `x0,x1,y` header + rows) and load through the same generic `load_data` path. |
| 9 | Strict file ownership; promoted module/test (if any) matches `INTERFACES.md`, ruff + pytest, inline agreement | **PASS** | `promoted_module: null`, `test_file: null` → **no** ruff/pytest/library-check pair owed (INTERFACES.md lists no module owned by this task). `owned_files` is exactly `01_learning/m01_03_regression_batches.ipynb`, and it is the only task file touched (its mtime 16:48:31 is QA's own re-execution refresh). No author write in `src/`, `tests/`, `scripts/`, any `__init__.py`, `PROGRESS.md`, or sibling notebooks: newest `src/`+`tests/` writes are 16:01 (`tokenizer.py`/`test_tokenizer.py`, the concurrent `m07_01_tokenization` promoted module) and `common.py`/`test_common.py` are 2026-12-11 19:25. |
| 10 | `./books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes predate the author claim: `dl` 2026-12-12 13:13:14, `b1` 2026-12-11 19:12:21, `b2` 19:12:22. Governance predates the author window (claim 16:34:42 local): `AGENTS.md` 13:22:02, `CURRICULUM.md` 13:21:24, `pyproject.toml`/`uv.lock` 13:22:06, `INTERFACES.md` 13:23:29, `task_ctl.py` 13:21:40, `nb_tool.py` 13:34:52, `.agents/roles/*` 2026-12-11 19:32; `STYLE_GUIDE.md` 16:34:15 and `PROGRESS.md` 16:33:27 both predate the author claim at 16:34:42 (orchestrator/integrator writes, not this task). `artifacts/tmp/` is **empty** (no `m01_03_regression_batches/` dir); `artifacts/fixtures/m01_regression/` holds only the three notebook-written CSVs. |

**Result: 10/10 PASS → VERDICT: PASS.** Four non-blocking advisories in §8; none is a reproduced contradiction of quoted stdout.

---

## 2. Mechanical checks (verbatim)

```text
$ uv run python scripts/nb_tool.py execute 01_learning/m01_03_regression_batches.ipynb --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\01_learning\m01_03_regression_batches.ipynb in 11.7s (device=cpu, timeout/cell=60s)
# wall clock (Stopwatch around the command, includes uv startup): 12.98 s   [exit 0]

$ uv run python scripts/nb_tool.py validate 01_learning/m01_03_regression_batches.ipynb --require-executed
PASS 01_learning\m01_03_regression_batches.ipynb (kernel=llm-reasoning-lab, code=20, cells=52)
```

`nb_tool stats --json`:

```json
{
  "total_cells": 52,
  "markdown_cells": 32,
  "code_cells": 20,
  "markdown_words": 10773,
  "avg_words_nontrivial_markdown": 336.7,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 20,
  "tracebacks": 0,
  "has_fast_demo": false,
  "stub_markers": [],
  "path": "01_learning\\m01_03_regression_batches.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

Determinism: every code cell was re-executed in one fresh interpreter and its captured stdout
compared against the stored stream output — **20/20 MATCH**
(`[1],[3],[6],[8],[10],[13],[16],[18],[20],[23],[27],[29],[31],[34],[38],[40],[42],[44],[46],[49]`;
cells [13],[23],[34],[49] are the intentionally unexecuted starter stubs and produce no output).
Quoted-output audit: **95/95** lines inside walkthrough ```text blocks appear verbatim in the
preceding code cell's refreshed stdout; **0** mismatches.

---

## 3. Previous-round (attempt 1) defects — all four fixed and re-verified

| Attempt-1 fix requirement | Current cell state | QA measurement |
| :--- | :--- | :--- |
| 1. [45] wrong parameter count ("roughly nineteen thousand") | [45] now quotes `trainable parameters: 9697`, "roughly ten thousand numbers", and [44] prints the count | `2·96+96 + 96·96+96 + 96·1+1 = 9697`; [44] output `trainable parameters: 9697` |
| 2. [19] "four trainable numbers" for `nn.Linear(2, 1)` | [19] now says "`trainable parameters: 3`, meaning two weights and one bias", and [18] prints `trainable parameters: 3` | `weight (1,2)=2 + bias (1,)=1 → 3`; [18] output `trainable parameters: 3` |
| 3. [32] quoted blow-up did not follow from "one call per epoch" | [31] now measures all three placements, printing `per batch / per epoch / per never`; [32] quotes each and its `Watch out` ties the trigger to the matching variant | measured `0.12158648669719696` / `0.12955302000045776` / `8.675822142359257e+21`; a from-scratch "never `zero_grad`" loop gives the identical `8.675822142359257e+21` (`manual_never_equals_train_for_never == True`) |
| 4. [9] false causal rationale for `0.088243` vs `0.0925` | [8] now prints both estimates; [9] attributes the gap to the **realised mean** of y and decomposes it | `mean(y)=0.292966`, `0.292966²=0.085829`, `+0.05²=0.0025` → `0.088329`; gap `0.004257 = 0.004171 + 0.000086` (measured `0.004171` and `8.6e-05`, sum `0.004257`) |

No numeric drift was introduced elsewhere: all 20 stored stdout blocks replay byte-identically and
the quoted values in the untouched cells (e.g. `0.088243`, `0.153688`, `0.121586`) are unchanged.

---

## 4. Gotcha reproduction table — every `Watch out` re-run on `torch 2.15.0+cpu`

| Cell | Claim | QA measurement | Reproduces |
| ---: | :--- | :--- | :--- |
| [4] | `torch.arange(-1.2, 1.2, 0.1)` loses a row | `len=24`, last `1.100000023841858` | ✅ |
| [7] | `(3,1)` vs `(3,)` target silently broadcasts | `1.3888888359069824`; warning quoted verbatim: `Using a target size (torch.Size([3])) that is different to the input size (torch.Size([3, 1])). This will likely lead to incorrect results due to broadcasting. Please ensure they have the same size.` | ✅ |
| [9] | dropping `zero_grad()` still "works" | 40 steps → last loss `0.106828`, `w = 0.973738` | ✅ |
| [11] | `lr=1.5` destroys the weights | first five `[0.83912, 0.513699, 1.158338, 4.34726, 17.294353]`, final `nan`, `w nan` (`lr=1.5 final: nan | w nan`) | ✅ |
| [17] | one column into `nn.Linear(2,16)` | `RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (60x1 and 2x16)`; the `(60,3)` variant gives `(60x3 and 2x16)` | ✅ |
| [19] | standardised targets rescale the loss | same predictions vs standardised targets → `0.978796` (raw `0.153688`) | ✅ |
| [21] | removing `Tanh` collapses the stack | final `0.153688`, identical at 6 dp to the linear ceiling; params `65` vs `3` | ✅ |
| [28] | slicing past the end is legal, MSE → `nan` | `toy[40:44]` shape `(0, 2)`; `F.mse_loss` on it → `nan`; `toy[8:12]` shape `(2, 2)` | ✅ |
| [30] | removing `zero_grad()` accumulates batch gradients | shuffled batches of [29]: cosine `0.051067` after one, `0.098567` after two (accumulated); **natural-order** batches, zeroed first: `0.169037` after one, `0.398521` after two — exactly the quoted pair (advisory A1) | ✅ (natural order) |
| [32] | wrong `zero_grad` placement distorts the loss | per batch `0.12158648669719696`; per epoch `0.12955302000045776`; per never `8.675822142359257e+21`; per-epoch is `0.007967` higher (measured `0.0079665…`) | ✅ |
| [39] | third slice by its own percentage loses a row | `7 + 1 + 1 = 9`; `int(0.15·10) = 1`; `int(0.15·60) = 9` | ✅ |
| [41] | a global RNG draw depends on every earlier draw | `set_seed(123); randn(3)` → `[-0.11146711558103561, 0.12036294490098953, -0.3696345090866089]`; after one draw → `[0.12036294490098953, -0.3696345090866089, -0.2404179722070694]` | ✅ |
| [43] | re-drawing the permutation leaks validation into train | `order[:n_val] = [11, 10, 23, 3, 1, 35, 16, 40, 7]`, overlap `9 of 9` with `train_idx` | ✅ |
| [43] | pre-split statistics leak | full mean `0.02538` / sd `0.501841`; train mean `0.012716` / sd `0.476714` | ✅ |
| [45] | `snapshots[601]` is not a saved key | `KeyError: 601`; snapshot keys `0,100,…,1900`; raw `argmin(val_curve)` → epoch `40`; smoothed `best_epoch` `601` → checkpoint `600` | ✅ |
| [47] | the live model holds the last loaded weights | after `load_state_dict` val `0.171431` vs log `0.262239` | ✅ |

**16/16 gotcha assertions reproduce** (the `[30]` pair is exact on natural-order batches; see A1).

---

## 5. Starter-cell solutions and wrap-up exercises re-executed

| Cell | Expected block | QA measurement | Reproduces |
| ---: | :--- | :--- | :--- |
| [14] | `0.08824` / `0.808453` / `0.002411` / `0.808453` + `b: 0.292966` | `(0.08824, 0.808453)`; bias model `(0.002411, 0.808453, 0.292966)`; `x.mean() = 2.38e-09` (centred, so the slopes agree) | ✅ |
| [24] | `hidden= 2: 0.118568`, `8: 0.011999`, `32: 0.007683` | identical strings | ✅ |
| [35] | `60 updates with batch=20: 0.142229` | `0.142229` (advisory A3 on the quoted "within 0.000042") | ✅ |
| [50] | `90/5/5 split: 54 + 3 + 3` | `54 + 3 + 3` (`int(0.9·60)`, `int(0.05·60)`, remainder) | ✅ |
| [51] Ex A | `2.561137080192566e-09` | identical | ✅ |
| [51] Ex B | `0.966789` / `0.165695` | `(0.966789, 0.165695)` | ✅ |

---

## 6. Cited-number cross-check (22 independent re-measurements, all matched)

Walkthrough ```text blocks were machine-compared to refreshed stdout: **0 mismatched lines** in each
of the 15 executed-path walkthroughs ([4],[7],[9],[11],[17],[19],[21],[28],[30],[32],[39],[41],
[43],[45],[47]). Independently re-measured derived/quoted values:

| Value | Where quoted | Measurement |
| :--- | :--- | :--- |
| `mean of y: 0.292966` | [3], [9], [11] | `0.292966` |
| `F.mse_loss (mean): 0.5`, `(sum): 1.5` | [6]/[7] | `0.5` / `1.5`; default loss `dim()==0`; `reduction="none"` → `(3,1)` |
| `leftover error … 0.0925`, `realised mean … 0.088329` | [8]/[9] | `0.0925` / `0.088329` |
| `loss at the start: 0.107319`, `after 40 steps: 0.088243` | [8]/[9] | `0.107319`, `0.088243` |
| `final loss: 0.002411`, `improvement: 36.6 x` | [10]/[11] | `0.002411`, `36.6` (`36.61`) |
| `target variance: 0.158967`, `share … 0.9668` | [16]/[18]/[19] | `0.158967`, `0.9668` (`0.153688/0.158967`) |
| `trainable parameters: 3` / `65` / `9697` | [18]/[20]/[44] | `3`, `65`, `9697` |
| `loss after 400 steps: 0.153688` | [18]/[19] | `0.153688` |
| `final loss: 0.008118`, `ratio: 18.9 x` | [20]/[21] | `0.008118`, `18.9` |
| `explaining 1 − 0.008118/0.158967 ≈ 94.9 percent` | [21] | `94.89 %` |
| `cosines … 0.051067 … 0.223154`, mean `0.145259` | [29]/[30] | identical |
| `norm ratios … 3.9 … 13.4`; mean cosine `1.0`, mean norm ratio `1.0` | [30] | `3.87467 … 13.414313`; `1.0`, `1.0` |
| `60 updates … 0.142187 / 0.142190 / 0.177537` | [31]/[32]/[33] | identical |
| `360 updates … 0.070194 / 0.070830 / 0.086512`, gap `0.000636` | [31]/[32] | identical, `0.000636` |
| `per batch/epoch/never` triple | [31]/[32] | `0.12158648669719696` / `0.12955302000045776` / `8.675822142359257e+21` |
| `60 updates … 0.142229`, `within 0.000042` | [35] | `0.142229`; exact range `4.222989e-05` (A3) |
| `sizes: 60 -> 42 + 9 + 9`, `covered 60 of 60` | [42]/[43] | `42+9+9=60`, union `60` |
| `leaked_val … [11, 10, 23, 3, 1, 35, 16, 40, 7]`, `9 of 9` | [43] | identical, overlap `9` |
| `clean std 0.398707`, `noisy std 0.501841`, noise draw sd `0.33149`, corr `−0.0643` | [40]/[41] | identical; variance increase `0.092877 < 0.16` |
| `smoothed min epoch 601`, `checkpoint 600`, `factor of twenty-two` | [44]/[45] | `601`, `600`, `21.85` |
| `train [0.009839, 0.262239, 0.448308]`, `epoch 600 [0.07373, 0.171431, 0.170817]`, `2.62 x` | [46]/[47] | identical; `45.56 x` and `2.62 x` |
| `within 0.000003` of sixty full-batch updates | [51] | exact `3.0100345611572266e-06` (A2) |

---

## 7. Originality and PDF fidelity (narrow slice pp. 82–124)

- Tokenised both texts (`[a-z0-9]+`, lower-cased): **13,778 PDF tokens** vs **11,520 notebook Markdown
  tokens**. Shared contiguous shingles: **0** at n = 8, 10, 12 and 16. No sentence, caption, listing
  comment, or exercise wording is copied; the book is used for coverage only.
- Spot-checked concepts against the slice (all consistent, all freshly worded):
  - **MSE / single neuron** — book: "minimizes the square error (error ** 2) because the weight update
    is proportional to the negative derivative of the squared error"; notebook: its own MSE formula,
    hand arithmetic and `F.mse_loss` toy. Consistent.
  - **Bias** — book: "add a bias … permit your neuron to also represent regression lines or planes
    that don't pass by the origin"; notebook: "a line with no intercept is a smaller family of lines"
    (`0.3² = 0.09` floor). Consistent and independently explained.
  - **Two-layer nonlinear model** — book: "a single linear neuron can model only linear functions, a
    two-layer neural network with one hidden layer can also model nonlinear functions"; notebook:
    "one flat plane" vs "a sum of bent ridges" with its own `tanh` stack. Consistent (notebook chooses
    `tanh`, its own design choice).
  - **Batches** — book: "batch training (sometimes referred to as mini-batch training) … more effective
    in avoiding local minima, as averaging across a batch … smooths out the error landscape"; notebook:
    the equal-updates experiment proving six batch gradients average to the full gradient. Consistent.
  - **Splits / early stopping** — book: training/validation/testing roles, holdout terminology, and
    "early stopping … complicated by the fact that the validation error may fluctuate … producing
    multiple local minima"; notebook: its own 70/15/15 split and a smoothed (window 9) early-stopping
    rule that directly addresses that fluctuation. Consistent.
- Header anatomy [0] complete and in order: title `# 1.3 — Regression, Batches, and Data Splits`,
  Module/Source/Topic, `**Printed pages:** 52–94 · **PDF pages:** 82–124`, hook, Prerequisites,
  What you will learn (4 items matching the task), New PyTorch features table, Previously learned
  features used (all three referenced gap APIs linked).

---

## 8. Advisories (non-blocking, no fix required for PASS)

- **A1 — `[30]` gotcha batch ordering is unstated.** The quoted pair `0.169037` (after one batch) /
  `0.398521` (after two accumulated) is exactly reproducible with **natural-order** batches
  (`x2[:10]`, `x2[10:20]`, grads zeroed once first). With the **shuffled** batches actually printed by
  `[29]`, the same remove-`zero_grad` experiment instead gives `0.051067` after one and `0.098567`
  after two (non-accumulated batch cosines are `0.051067…0.223154`, as printed). The claim is real and
  executed; only the batch order is under-specified, so a future author edit should add "on the first
  two batches in natural order" (or quote the shuffled numbers). Not a rubric-5 failure: the claim
  reproduces under a legitimate execution and the surrounding mechanism (`flat_gradient`'s
  `zero_grad`) is correct.
- **A2 — `[51]` "within `0.000003`".** The quoted 6-dp values (`0.142187` vs `0.142190`) differ by
  exactly `0.000003`, but the unrounded difference is `3.0100345611572266e-06` (0.34 % over the stated
  bound). The cited stdout matches the notebook and the statement is exact at printed precision;
  `0.000004` would be strictly true.
- **A3 — `[35]` "all three within `0.000042` of each other".** Exact three-way range is
  `4.222989082336426e-05` (0.55 % over the stated bound; exact `0.000042` at the printed 6-dp values).
  Same class as A2.
- **A4 — planned forward link.** [51] links `../02_training/m02_01_optimizers.ipynb`, which is not on
  disk (`02_training/` is absent). Its path matches `tasks/items/m02_01_optimizers.json`
  (`notebook_path: "02_training/m02_01_optimizers.ipynb"`, `depends_on: ["m01_03_regression_batches"]`,
  status `queued`) and appears in `tasks/meta/seed_manifest.json`; this is the accepted
  planned-forward-link pattern ruled on in the `p0_01`/`p0_04`/`p0_07`/`p0_08`/`m01_01`/`m01_02`
  reviews. No action.
- **A5 — informal roundings** (unchanged from the attempt-1 review): [11] "factor of thirty-seven" for
  `36.61`, [45] "factor of twenty-two" for `21.85`, [47] "factor of forty-five" for `45.56`. All are
  prose roundings of quoted stdout; acceptable.

---

## 9. Verdict

**VERDICT: PASS — 10/10 rubric points.** The notebook is structurally excellent (52 cells, 10,773
Markdown words, four lessons with 4/3/3/5 code cycles, 4 ASCII diagrams, 16 gotchas over 15
walkthroughs, exactly 4 starter cells, 5 `<details>` blocks, longest code cell 34 lines), executes
cleanly on CPU in **11.7 s** (wall 12.98 s) with a byte-identical 20/20 replay, contains **0**
verbatim 8/10/12/16-word overlaps with the PDF slice, uses `get_artifacts_dir()`/`get_device()`
throughout, and keeps ownership and scratch hygiene clean. The four attempt-1 accuracy defects are
fixed and independently re-measured; every one of the 16 gotcha assertions reproduces on
`torch 2.15.0+cpu`; 95/95 quoted output lines and 22 independently re-measured values match executed
stdout. No `promoted_module`/`test_file` is set, so no ruff/pytest/library-check wrap-up cell is owed.
The single residual accuracy risk is advisory A1 (an under-specified batch ordering in one gotcha
example), plus two 6-dp-derived bounds (A2/A3) that are exact at the precision the notebook prints.

Transition: `in_review → ready_to_integrate` with this report,
`--verified-cmd "qa execute+validate+rubric"`, QA duration **470 s**.

---

## M0-removal migration (2026-12-15)

**Verdict: PASS.** Independent QA `qa-m0-content` (did not author these edits) re-verified the M0-removal migration; task state remains `done` (no `task_ctl` transition). QA edited no notebook prose/code, `src/`, `tests/` or governance; the notebook was only re-executed to refresh outputs.

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Backup integrity vs `artifacts/archive/pre_m0_removal_backup.zip` | **PASS** | 52 → 58 cells. 20 pre-existing code cells: 18 have identical source and output text; 2 intentional edits: [1] adds `from torch import nn` (output identical), [6] adds the `nn.MSELoss()` equivalence lines while preserving every previous line (output adds exactly the two new quoted lines). 2 new code cells: [45] (`state_dict`/`load_state_dict` toy) and [52] (`torch.save`→`torch.load` round-trip). New Markdown [44],[46],[51],[53]; edited Markdown [0],[2],[5],[7],[9],[26],[48],[50],[54],[57]. The round-trip follows the migration instruction: it saves the real best snapshot under `DATA_DIR` (`get_artifacts_dir`), loads it back, checks tensors/scores, deliberately loads into a wrong-width stack to show the `RuntimeError`, and unlinks the file. |
| Required lessons | **PASS** | Exact headings: `## 2.1 Regression with a single neuron` [2], `## 2.2 Nonlinear regression with hidden layers` [15], `## 2.3 Mini-batches and stochastic gradient descent` [25], `## 2.4 Train, validation, and test splits` [36]. |
| Header / prerequisites | **PASS** | Prerequisites link M1.1 §1.0/§1.3 and M1.2 §1.5/§1.6/§1.8; "New PyTorch features" covers all 8 owned APIs (`F.mse_loss`, `nn.MSELoss`, mini-batches, split, `state_dict`, `load_state_dict`, `torch.save`, `torch.load`); all 3 referenced APIs (`torch.optim.SGD`, `.backward`, `DataLoader`) have reminders + resolving links to their owners (`m01_01`/`m01_02`). |
| JIT micro-lessons | **PASS** | `F.mse_loss` + `nn.MSELoss` equivalence toy [6]/[7] before `F.mse_loss` production use [8] (`nn.MSELoss` is additionally used in M2.3); mini-batches [27]/[28] before [29]; split [38]/[39] before [42]; `state_dict`/`load_state_dict` toy [45]/[46] before snapshot use [47]/[49]; `torch.save`/`torch.load` md [51] + executed round-trip [52] + walkthrough [53] at first use. All toys are executed; [45] and [52] print keys/shapes/device and are followed by line-by-line walkthroughs. |
| Referenced gap APIs | **PASS** | 3/3 reminders + links to current owners (`torch.optim.SGD`, `.backward` → `m01_01`; `DataLoader` → `m01_02`); all resolve. |
| Quoted outputs / gotchas / solutions | **PASS** | Fresh replay of 22 code cells: 0 stdout mismatches; 17 output-quote blocks / 112 lines match the immediately preceding stdout (5 ASCII diagrams excluded); 6/6 expected blocks (12 lines; 4 solutions + 2 exercises) re-executed exactly. 2 new WOs verified: `state_dict()` live views (editing weights moves the saved dict; frozen clones restore; `missing/unexpected` empty) [46]; shape-mismatch `RuntimeError` naming `0.weight` `(96,2)` vs `(8,2)`, then file deletion [53]. Re-measured claims: both bare `state_dict()` snapshots show the final 9.0; save/reload max diff `0.0`; scores `[0.07373, 0.171431, 0.170817]`; checkpoint `41693` bytes; `checkpoint still on disk: False`. [7]'s prior gotcha text is unchanged and its original output lines are preserved. |
| Depth floors + Enki rhythm | **PASS** | `stats`: 58 cells (36 md / 22 code), markdown words **12,621** (`11,630` fences stripped; 4-lesson floor 1,600), `details_blocks: 5`, `starter_code_cells: 4`, `tracebacks: 0`, `stub_markers: []`. Per lesson (md words / non-starter code / `Watch out`): 2.1 2,722/4/4; 2.2 1,626/3/3; 2.3 2,124/3/3; 2.4 3,779/7/7 (tail largest). Every lesson has Key takeaway + Try it yourself + exactly 1 starter + `<details>`; 5 ASCII diagrams; longest code cell **34 lines** [47]; no duplicate cells. |
| Execution / validation | **PASS** | `execute --device cpu --timeout 60` → **11.3 s** in-tool (wall 12.41 s, exit 0); `validate --require-executed` → `PASS … (kernel=llm-reasoning-lab, code=22, cells=58)`; `read-outputs` exit 0; notebook JSON `nbformat 4.5`, 58/58 unique ids, execution counts 1–22, 0 error outputs. |
| Banned refs / links / course check | **PASS** | 0 occurrences of `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0`, or stale old lesson citations; **14/14** relative links resolve; `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`. |
| Ownership / hygiene | **PASS** | `books/` and `src/`/`tests/` untouched; fixture dir holds only the three notebook-written CSVs (`best_snapshot.pt` removed by [52], verified absent); `artifacts/tmp/m01_03_regression_batches/` absent; only owned notebook outputs refreshed (execution metadata/chunking; all output text byte-identical). |

**Runtime / cells checked.** 11.3 s in-tool (wall 12.41 s); 58 cells total, 22 code cells replayed, 6 solution snippets, 17 output-quote blocks / 112 lines, 2 new `Watch out` callouts, 5 ASCII diagram blocks.
**Findings.** None blocking.
