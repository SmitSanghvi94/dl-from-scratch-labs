# QA Review — `m02_01_optimizers` (M2.1 Optimizers: From SGD to AdamW) — attempt 2

Reviewer: `qa-wf8-m02_01_optimizers` (fresh: `author_history[-1] = author-wf8-m02_01_optimizers`)
Task: `tasks/items/m02_01_optimizers.json` · wave 6 · attempts 2/2 · `promoted_module: null`, `test_file: null`
Notebook: `02_training/m02_01_optimizers.ipynb` (69 cells: 42 markdown, 27 code) · `requires_fast_demo: false`
Source slice: `dl` PDF pp. 95–108 (printed 65–78) + `b1` PDF pp. 335–343 (printed 313–321)
Review date: 2026-12-12 · host: Windows 11 x86_64, CPU-only, torch 2.15.0+cpu

| Item | Value |
| :--- | :--- |
| Execution runtime | **8.8 s** reported by `nb_tool execute --device cpu --timeout 60`; wall clock **10.1 s** (includes `uv` startup), exit 0 |
| `validate --require-executed` | `PASS 02_training\m02_01_optimizers.ipynb (kernel=llm-reasoning-lab, code=27, cells=69)` |
| Tracebacks | **0** |
| Promoted module / test | `null` / `null` → ruff, pytest and the module-vs-inline wrap-up cell are **N/A** (not run) |
| Verdict | **PASS** — **10/10 rubric points PASS**; all 5 attempt-1 rubric-5 failures verified fixed |

---

## 1. Commands executed (verbatim)

```text
uv run python scripts/task_ctl.py claim --role qa --agent qa-wf8-m02_01_optimizers --task-id m02_01_optimizers --json
  -> claimed, status in_review, confirm: review -> in_review (qa-wf8-m02_01_optimizers)

uv run python scripts/nb_tool.py execute 02_training/m02_01_optimizers.ipynb --device cpu --timeout 60
  -> EXECUTED F:\PyWorkings\LLMTutSebastianRuska\02_training\m02_01_optimizers.ipynb in 8.8s (device=cpu, timeout/cell=60s)
  -> EXITCODE=0 ; WALL_SECONDS=10.1   [Stopwatch around the command, includes uv startup]

uv run python scripts/nb_tool.py validate 02_training/m02_01_optimizers.ipynb --require-executed
  -> PASS 02_training\m02_01_optimizers.ipynb (kernel=llm-reasoning-lab, code=27, cells=69)   [exit 0]

uv run python scripts/nb_tool.py stats 02_training/m02_01_optimizers.ipynb --json      (verbatim in §2)
uv run python scripts/nb_tool.py read-outputs 02_training/m02_01_optimizers.ipynb      (all 69 cells reviewed)

# Independent re-execution: all 27 code cells were re-run top-to-bottom in a FRESH process
# (artifacts/tmp/_qa_m02_01/verify1.py) and every produced output was compared with the
# outputs stored in the notebook: 27/27 identical, 0 differences => no stale or invented output.
```

## 2. `stats` snapshot (verbatim, measured after this QA execution)

```json
{
  "total_cells": 69,
  "markdown_cells": 42,
  "code_cells": 27,
  "markdown_words": 11901,
  "avg_words_nontrivial_markdown": 283.4,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 27,
  "tracebacks": 0,
  "has_fast_demo": false,
  "stub_markers": [],
  "path": "02_training\\m02_01_optimizers.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

## 3. Ten-point rubric table

| # | Check | Result | Evidence (cell-indexed) |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `nbformat 4.5`, `metadata.kernelspec.name = llm-reasoning-lab`; `validate --require-executed` PASS (69 cells, 27 code); execution counts `1..27` all present and unique; 0 error outputs; 0 tracebacks |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s when `requires_fast_demo` | **PASS** | `execute --device cpu --timeout 60` → **8.8 s** (wall 10.1 s), exit 0, 0 tracebacks. `requires_fast_demo: false`, so the fast-demo ceiling does not apply; 8.8 s is far below it anyway. A second full re-execution in a fresh process reproduced all 27 outputs byte-for-byte (deterministic) |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stub markers, no >40-line code wall | **PASS** | Exact headings: `## 2.5 SGD, momentum, and the optimizer landscape` [3], `## 2.6 RMSProp and adaptive learning rates` [22], `## 2.7 Adam and AdamW: decoupled weight decay` [35], `## 2.8 Choosing and tuning a learning rate` [53]. Depth: 11,901 markdown words (floor 1,600 for 4 lessons); per-lesson words 2,795 / 1,657 / 2,179 / 2,182 (split-based recount); 27 code cells, longest **23** lines [13]/[23]; 4 starter cells; `stub_markers: []`; tail lesson 2.8 is 15 cells [53]–[67] ending in a closed-form least-squares check [63]/[64] — no compression. Requested `/tmp`-clean evidence in §9 |
| 4 | Every `owned_gap_apis` API has a toy-tensor JIT micro-lesson before production use; every `referenced_gap_apis` reminder + working link | **PASS** | `momentum` JIT [10] md → [11] code (prints `w`, `grad`, `momentum_buffer`, and now `toy params: torch.Size([1]) torch.float32`) → [12] walkthrough, before first use [15]; `torch.optim.RMSprop` [25] → [26] (`scales shape/dtype: torch.Size([2]) torch.float32`) → [27], before [28]; `torch.optim.Adam` [36] → [37] (`p: torch.Size([1]) torch.float32`; `exp_avg`/`exp_avg_sq`/`step`) → [38], before [42]; `torch.optim.AdamW` [39] → [40] (`q: torch.Size([1]) torch.float32`) → [41], before [42]. Each toy is a standalone `nn.Parameter` experiment with a walkthrough. Referenced APIs: `.zero_grad` [0] → `part0_pytorch_foundations/07_training_loop.ipynb` resolves; `.backward` [0] → `part0_pytorch_foundations/04_autograd.ipynb` resolves; `.step` [0] → `07_training_loop.ipynb` resolves (one-sentence reminder each) |
| 5 | Every non-starter code cell followed by an accurate line-by-line walkthrough whose cited shapes/numbers match actual stdout, with a concrete gotcha that reproduces | **PASS** | All 23 output-producing code cells are followed by a walkthrough that quotes their stdout; **every quoted value in every fenced output block matches the executed stdout exactly**, and every derived number/claim was re-measured (§5–§7). All 5 attempt-1 failures are fixed (§4). 22 concrete gotchas, all re-executed and reproducing (§6). One walkthrough [5] carries its gotcha inline (broadcast `(64,1)−(64,) → (64,64)`) rather than as a `> **Watch out:**` callout — the lesson-level callout floor is met and the claim reproduces (advisory A3) |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | 2.5: [19] `### Key takeaway` + `### Try it yourself`, [20] starter, [21] `<details>`; 2.6: [32]/[33]/[34]; 2.7: [50]/[51]/[52]; 2.8: [65]/[66]/[67]; plus wrap-up book-exercise `<details>` [68]. Exactly 4 starter cells (`starter_code_cells: 4`, indices 20/33/51/66, comment stubs only), `details_blocks: 5` |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | Originality vs the narrow PDF slice: **0 shared 8-word shingles** vs `dl` 95–108 (4,484 shingles), **0** vs the book's actual optimizer text `dl` 73–77 (printed 44–45, 1,611 shingles), **0** vs `b1` 335–343 (2,308 shingles); longest common word run = **4 / 4 / 2** words. 4 ASCII diagrams, one per lesson: loss-valley contours [3], RMSProp per-coordinate scaling [22], coupled-vs-decoupled decay [35], warmup+cosine shape [53]. LaTeX: 0 cells with an odd unescaped `$` count, 0 brace mismatches; symbols defined in words ($\eta$ [3], $\lambda$ explicitly separated from $w$ [35]) |
| 8 | Artifact I/O uses `get_artifacts_dir()`; device uses `get_device()`; `FAST_DEMO = True` and faithful `else:` both valid when required | **PASS** | [1] `set_seed(123)`, `DEVICE = get_device()`, prints `torch: 2.15.0+cpu` / `device: cpu`; `DATA_DIR = get_artifacts_dir("fixtures/m02_optimizers")` → `artifacts/fixtures/m02_optimizers/` holding `data_ravine.csv` (3831 B) and `data_mixed_scale.csv` (3851 B). Fixtures [4]/[23] are written once with explicit `torch.Generator().manual_seed(7/11)` and reloaded through the same `load_fixture` path; all loaded tensors `.to(DEVICE)`. No network/API-key/gated import (0 hits for `http`, `requests`, `urllib`, `huggingface`, `tiktoken`); no `.cuda()`, no absolute paths, no `sys.path`, no `os.chdir`; every random draw seeded (global `set_seed`, generators 7/11, `set_seed(5)` inside `train_linear` and before the zero-grad/group experiments). Manifest sets `requires_fast_demo: false` and the notebook is fully local, so no demo/full branch is required; `has_fast_demo: false` is consistent (advisory A5 in the attempt-1 report remains true by design) |
| 9 | Strict file ownership; promoted module/test (if any) match `INTERFACES.md`, pass ruff + pytest, and match the inline implementation | **PASS** | `promoted_module: null` / `test_file: null` → no signature check, no ruff/pytest, no wrap-up library cell (not required). Ownership: only `owned_files[0]` (`02_training/m02_01_optimizers.ipynb`) is attributable. Author window was 2026-12-12 17:47:41–17:58:16 local (12:17:41Z–12:28:16Z): governance files all predate it (`AGENTS.md` 13:22, `INTERFACES.md` 13:23, `CURRICULUM.md` 13:21, `pyproject.toml`/`uv.lock` 13:22, `scripts/*` newest 13:34, `STYLE_GUIDE.md` 16:34), `src/`+`tests/` newest 17:45:11 (`book1/__init__.py`, Integrator) and other wave-6 modules (`book1/data.py` 17:10:24, `tokenizer.py` 16:01:12, `book2/verifier.py` 15:26:20) — none inside the window. Notebook mtime 18:09:58 is this QA output refresh (allowed). No `git` used (per QA brief) |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes `b1` 2026-12-11 19:12:21, `b2` 19:12:22, `dl` 2026-12-12 13:13:14 — none in the author window. `artifacts/tmp/m02_01_optimizers/` **does not exist**; intended fixtures live under `artifacts/fixtures/m02_optimizers/`. Duplicate Markdown: 0 exact duplicate md cells, 0 repeated sentences ≥ 60 chars, 0 md pairs with 5-word-shingle Jaccard > 0.10. QA scratch `artifacts/tmp/_qa_m02_01/` deleted before the transition |

## 4. Attempt-1 rubric-5 findings — re-verified fixed (exact cell, exact measurement)

All values below were produced by re-executing the notebook's own cells in a fresh process
(`torch 2.15.0+cpu`, same seeds/fixtures).

| # | Cell | Attempt-1 defect | Text now in the notebook | Fresh measurement | Status |
| ---: | ---: | :--- | :--- | :--- | :--- |
| 1 | [53] | sweep table quoted `38.5` as the 40-step final loss for `lr=0.001` (that is the *start* loss) | `0.001 37.455585 · 0.01 28.958076 · 0.1 0.017036 · 1.0 0.165823` | [54] stdout: `Adam lr=0.001 … last=37.455585`, `…0.01 … 28.958076`, `…0.1 … 0.017036`, `…1.0 … 0.165823` — **all four exact** | **FIXED** |
| 2 | [57] | “ten times worse than what `lr=0.4` achieved” (measured gap 42×) | “about forty times worse … `0.0191` against `0.0005` on the printed lines” | printed `0.0191 / 0.0005 = 38.2×`; exact `0.019105615… / 0.000452295… = 42.24×` | **FIXED** |
| 3 | [16] | “`lr=0.05` momentum run behaves like plain SGD at `lr=0.5`” (contradicted: 0.076190 vs 21,523,026) | “do not read that arithmetic as an equivalence … bounds are `2/λ_max = 0.4786` … and `2(1+β)/λ_max ≈ 0.9093` … this run ends at `0.076190` … while plain SGD at `lr=0.5` is already at `241678.7500` after only forty steps” | `2/4.1792 = 0.47856 → 0.4786`; `2·1.9/4.1792 = 0.90926 → 0.9093`; momentum last `0.076190`; [56] prints SGD `lr=0.5 last=241678.7500`; 60-step plain `lr=0.5` = `21523026.0` (consistent: far outside SGD's range) | **FIXED** |
| 4 | [55] | “`lr=0.001` might well reach `0.017` if you gave it 4000 steps” (measured 0.352585) | “It ends at `0.352585` … still more than twenty times above the `0.017036`” | [54] prints `Adam lr=0.001 over 4000 steps: last = 0.352585`; `0.352585 / 0.017036 = 20.70` | **FIXED** |
| 5 | [47] | decay “compounded into `0.241461`” (pure compounding predicts 0.4743) | “pure decay alone would remove `0.4743` … the measured net removal is smaller — `0.241461` … reports as `0.51` of the pure-decay prediction” | [46] stdout: `per-step multiplier: 0.995 | 40 steps: 0.8183`, `pure decay would remove: 0.4743 | net AdamW removal is 0.51 of that`; recomputed `0.995^40 = 0.8183`, `0.241461 / 0.4743 = 0.5091 → 0.51` | **FIXED** |

No new numeric claim was introduced by the rewrite that fails to reproduce: `0.9093`, “more than
twenty times”, “about forty times”, `0.51` and the four sweep rows are all measured above.

## 5. Cited-number cross-check (≥ 8 required; 45 independent re-measurements)

`2183.5` [3]/[9]/[24]/[64]/[68] ✓ · `4.1792` / `1.9140e-03` [3]/[8]/[9]/[64] ✓ · `0.4786` = 2/4.1792 [53]/[56]/[57]/[65]/[67] ✓ ·
`0.999071` [6]/[7] ✓ · `[1.0235, 1.0213]` [6]/[7] ✓ · `-0.2661 / 6.133` [6]/[7] ✓ · `2.0953 / 1.0477` (exact factor 2.0) [8]/[9] ✓ ·
`38.5008` (start loss) [13]/[54]/[55]/[56]/[65] ✓ · `0.100000/0.190000/0.271000` and `0.100000/0.280000/0.514000`, buffer `-2.34` [11]/[12] ✓ ·
`1.1019/1.603/1.9986` and `1.1019/2.1744/3.4148` [15]/[16]/[68] ✓ · `159.7×` (0.076190/0.000477) [16] ✓ ·
`steps<1.0: 4 vs 9`, flips `9 vs 1` [15]/[16] ✓ · `39.4307` and weight sum `11.8556` (true 6) [17]/[18]/[68] ✓ ·
leaky first six `23.9842, 6.5742, 0.1987, 9.929, 27.9268, 39.7461` [18] ✓ · `[1.0312, 0.1212]`, ratio `6.94`, cond `78.1` [23]/[24] ✓ ·
`10000.0` gradient ratio, moves `[0.99999, 1.0]` then `0.708876/0.708881 … 0.413377/0.413379` [26]/[27] ✓ ·
defaults `{'lr':0.1,'alpha':0.99,'eps':1e-08}` [26]/[27] ✓ · `0.000467` vs `2.535959` = 5427.6× (“about 5400”) [28]/[29]/[32]/[68] ✓ ·
ravine `0.000477` vs `0.000929` = 1.95× (“nearly twice”) [28]/[29] ✓ · RMSprop `0.005/0.05/0.5 → 20.0836/7.5922/0.0005` (100×) [30]/[31] ✓ ·
`exp_avg 0.200000 / exp_avg_sq 0.004000`, `m/√v = 3.162`, `p 0.9 → 0.800412` [37]/[38] ✓ · `KeyError 'exp_avg'`, `state_dict {}` before step [37]/[38] ✓ ·
`0.850000` and `0.708248` (0.85·0.95 = 0.8075, grad 1.7) [40]/[41] ✓ · Adam `0.900000…0.507964` with steps `0.1, 0.099588, 0.098826, 0.097647, 0.095975`; AdamW `0.95^n`; `0.95^5 = 0.773781` [42]/[43] ✓ ·
`6.53662395` both / `allclose True` / `max abs diff 0.0` / `|w| 2.610652` [44]/[45]/[50]/[68] ✓ ·
`0.00833` vs `0.241461` = 28.99× (“nearly thirty”) [46]/[47]/[68] ✓ · `0.995^40 = 0.8183`, pure `0.4743`, `0.51` [46]/[47] ✓ ·
`2.602321 / 2.369191` [46]/[47]/[50] ✓ · `0.997003`, `0.999^1000 = 0.3677`, 0.3 % over 3 steps [48]/[49] ✓ ·
sweep `37.455585/28.958076/0.017036/0.165823`, ratios `1699.8×` and `9.73×`, `0.352585` (`20.70×`) [54]/[55]/[65] ✓ ·
`SGD 0.4/0.45/0.5/1.0 → last 0.0005/0.0191/241678.7500/inf`, `step1 18.4424/31.3756/47.7400/400.1012`, first four `[38.5, 400.1, 4190.68, 43922.66]`, ratios `10.39/10.47/10.48` [56]/[57]/[65]/[67] ✓ ·
groups: `2`, `wd [0.1, 0.0]`, `params [1, 1]`, lr after edit `[0.05, 0.5]`, duplicate `ValueError` [59]/[60] ✓ ·
schedule `['0.0001', '0.00901', '0.01']`, last `1.98565e-05`, floor `1e-5`, `progress = 49/50`, peak exact [61]/[62] ✓ ·
`0.00047143`, `[3.4959, 2.5028]`, `b 0.5007`, lstsq `0.00000000` / `[3.0, 3.0]` / `b 0.5`, distance `0.7022` [63]/[64]/[68] ✓ ·
`√18 = 4.2426`, `8.15×` vs `1.23×` (Exercise B) [68] ✓.

**Not reproducible: none.** The three hedged phrases that a strict reader can quote are disclosed in
advisory A3 with their measured values; none is a factual error.

## 6. Gotcha / behavioural re-run ledger (22 gotchas, all reproduce)

| Cell | Claim | Fresh measurement |
| ---: | :--- | :--- |
| [2] | `DATA_DIR` is a `Path`; concatenating with `+` is wrong | `Path("a") + "b.csv"` → `TypeError: unsupported operand type(s) for +: 'WindowsPath' and 'str'` |
| [5] | `(64,1)` prediction minus a `(64,)` target broadcasts silently to `(64,64)` | `(torch.zeros(64,1) - torch.zeros(64)).shape == torch.Size([64, 64])` |
| [7] | corr 0.999071 is what creates the flat direction | `torch.corrcoef(x.T)[0,1] = 0.999071`; start-loss scale `0.2661² + 6.133² = 37.68 ≈ “38”` vs printed `38.5008` (approximate, see A3) |
| [9] | `len(x)=64` vs `x.numel()=128`; wrong divisor halves curvature | diag `2.0953` vs `1.0477`, ratio exactly `2.0`; `cond 2183.5`; eigen `1.9140e-03, 4.1792` |
| [12] | `.zero_grad()` clears `.grad` but **not** the momentum buffer | after `zero_grad()`: `.grad is None`, buffer unchanged (`-2.34` in [11]; re-measured `-1.8` after a 2-step run stays `-1.8`) |
| [14] | recorded loss is the pre-step loss; `lr=0` freezes it | `lr=0 losses: [38.5008, 38.5008, 38.5008]` |
| [16] | momentum at `lr=0.05` is ~160× worse than plain; both stability bounds | `0.076190 / 0.000477 = 159.7`; flips `1 vs 9`; increments `0.5011/0.3956` vs `1.0725/1.2404`; bounds `0.4786` / `0.9093` |
| [18] | without `.zero_grad()` the loss first **falls**, then runs away, no error | first six `23.9842, 6.5742, 0.1987, 9.929, 27.9268, 39.7461` from `38.5008`; final `39.4307`; weights `[6.3478, 5.5078]` sum `11.8556` vs true 6 |
| [24] | `x.std(dim=0)` is per-column; `dim=1` per-row | `x.std(dim=0) → [1.0235, 1.0213]`; `x.std(dim=1).shape == torch.Size([64])`; mixed std ratio `8.51` (see A3) |
| [27] | RMSProp first move is `lr/√(1−α) = 10·lr = 1.0`, not `0.1` | moves `[0.99999, 1.0]`, then `0.708876, 0.580246, 0.503765, 0.451706, 0.413377`; defaults `{'lr':0.1,'alpha':0.99,'eps':1e-08}` |
| [29] | RMSProp wins ~5400× on mixed scale, loses on the ravine | `2.535959 / 0.000467 = 5427.6`; ravine `0.000929 / 0.000477 = 1.95` |
| [31] | a copied `lr` is 100× too small for RMSprop | `25.5601 → 20.0836 / 7.5922 / 0.0005` at `0.005 / 0.05 / 0.5` |
| [38] | Adam state is lazy; `exp_avg` raises `KeyError`; `state_dict()` is safe | `dict(adam.state) == {}`; `KeyError 'exp_avg'`; `state_dict()["state"] == {}` → `True`; then `exp_avg 0.200000`, `exp_avg_sq 0.004000`, uncorrected `m/√v = 3.162`, `p: 1 → 0.9 → 0.800412` |
| [41] | `0.850000 = (1−ηλ) − η`; second step `0.708248` after decay `0.8075` and grad `1.7` | reproduced exactly: `q = 0.850000 → 0.708248` |
| [43] | coupled decay subtracts ≈ one `lr`/step; decoupled multiplies by `0.95` | `Adam 0.900000…0.507964`; `AdamW 0.950000…0.773781`; `0.95^5 = 0.773781` |
| [45] | `wd=0` makes Adam and AdamW bit-for-bit identical | `6.53662395` both; `allclose True`; `max abs diff 0.0`; `|w| = 2.610652` |
| [47] | decay is nearly 30× stronger in AdamW; both decayed runs fit worse | shrink `0.00833` vs `0.241461` → `28.99×`; losses `6.591846 / 8.133537` > `6.53662395` |
| [49] | AdamW defaults to `weight_decay=0.01`; 3 steps → `0.997003`; 1000 steps → `0.3677` | `defaults {'lr':0.1,'weight_decay':0.01}`; `0.999^3 = 0.997003`; `0.999^1000 = 0.3677` |
| [55] | fixed-budget sweep: 1700× / 10× / 20× claims | `1699.8×`; `9.73×`; `0.352585/0.017036 = 20.70×` |
| [57] | edge `2/4.1792`; explosion ~10.4–10.5×/step; `inf` at `lr=1.0`; `lr=0.45` ~40× worse | `0.4786`; `10.39, 10.47, 10.48`; `inf`; `38.2×` (printed) / `42.24×` (exact) |
| [60] | two groups keep their own `weight_decay`; editing a group's `lr` sticks; duplicate raises `ValueError`; an **unlisted** parameter stays quiet | `2`; `wd [0.1, 0.0]`; `params [1, 1]`; after edit `[0.05, 0.5]`; `ValueError - some parameters appear in more than one parameter group`; omission case: bias frozen (`moved? False`), no error |
| [62] | warmup `0.0001 → 0.00901 → 0.01`, last `1.98565e-05`, peak exact | `['0.0001','0.00901','0.01']`; last `1.98565e-05`; `max==peak: True`; `progress = 49/50` |
| [64] | least-squares answer `[3.0, 3.0]`, `b=0.5`, loss `0.00000000`; trained `[3.4959, 2.5028]`, `0.7022` away | all exact; `√18 = 4.2426`; curvature `1.9140e-03` quoted correctly |

**Starter-cell / exercise solutions re-executed — all 6 reproduce exactly:**

| Cell | Expected output | Measured |
| ---: | :--- | :--- |
| [21] | `final loss: 0.000470`, `first step below 1.0: 5` | `0.000470`, `5` |
| [34] | `final loss: 0.000893`, `weights: [3.01, 29.75]` | `0.000893`, `[3.01, 29.75]` (narrow shortfall `0.2502` = “0.25 short”) |
| [52] | `same weights: True`, `max abs difference: 0.0` | `True`, `0.0` |
| [67] | `SGD lr=0.02 last=0.0550`, `0.1 last=0.0005`, `0.5 last=241678.7500` | exact |
| [68] Ex. A | `SGD lr=0.005 last=16.0056`, `0.5 last=2.5360` | exact (start `25.5601`; “about two thirds” = `0.626`) |
| [68] Ex. B | `Adam last=0.022414 |w|=4.163116`, `AdamW last=0.182685 |w|=3.946081`, gap `8.15×` vs `1.23×` at 40 steps | exact |

## 7. Lessons, gap APIs, PDF fidelity, originality, links, ownership

- **Required lessons** — all four present verbatim as `##` headings, each with multi-cycle Markdown→Code→Markdown
  depth (8 / 5 / 7 / 6 code cells) and its own Key Takeaway / Micro-Exercise / starter / `<details>` solution.
  No rushed tail: lesson 2.8 holds the sweep [54], the stability edge [56], `param_groups` [58]–[60], the
  warmup+cosine schedule [61]–[62] and the closed-form check [63]–[64].
- **Gap APIs** — four owned APIs each have a dedicated toy in the correct order relative to production use (§3 row 4),
  and each toy now prints `shape`/`dtype` (attempt-1 advisory A4 fixed). The three referenced APIs each get a
  one-sentence reminder plus a resolving relative link in the header [0].
- **PDF fidelity** — `dl` 95–108 (the manifest slice) contains **0** occurrences of SGD/momentum/RMSprop/Adam/
  AdamW/optimizer; it is the chapter's batch/mini-batch training and train/val/test material (`batch` ×59,
  `mini-batch` ×3), so it cannot corroborate the four optimizer lessons. The book's actual optimizer text is
  `dl` PDF **74–75** (printed 44–45): momentum is described qualitatively (“weights gain momentum and take larger
  steps … weights that change direction frequently take smaller steps”) and RMSprop/Adam are offered as
  `dl.RMSprop(lr=0.001)`. The notebook's treatment is consistent with that text and goes far beyond it.
  `b1` 335–343 confirms every `b1` attribution: linear warmup `initial_lr=0.0001 → peak_lr=0.01`, `min_lr =
  0.1 * initial_lr`, cosine decay, `torch.optim.AdamW(model.parameters(), weight_decay=0.1)`, `param_groups[i]["lr"]`
  writes, and gradient clipping — all four claims in [35], [43], [53], [62], [68] check out.
- **Originality** — 0 shared 8-word shingles against `dl` 95–108, `dl` 73–77 and `b1` 335–343; longest common word
  run 4 / 4 / 2. No duplicated Markdown (0 exact, 0 repeated ≥60-char sentences, 0 shingle-Jaccard pairs > 0.10).
- **Links** — 9 relative links, 8 resolve; [68] links `../02_training/m02_02_regularization.ipynb`, not yet on disk
  but exactly the `notebook_path` of the `queued` task `tasks/items/m02_02_regularization.json` — accepted
  planned-forward-link pattern (A2).
- **Artifacts / offline / device** — `get_artifacts_dir()` only; two 3.8 KB CSV fixtures regenerated only when
  missing and loaded via the same loader; no network; `get_device()` → `cpu` printed next to `torch.__version__`;
  no hardcoded CUDA; all randomness seeded and deterministic across two independent processes.
- **Ownership / governance** — §3 rows 9–10; `books/`, governance, `scripts/` untouched in the author window;
  `artifacts/tmp/m02_01_optimizers/` absent; no stub markers; no code cell > 23 lines.
- **Promoted module/test** — none (`null`), so `ruff`/`pytest` and the module-vs-inline wrap-up cell are not applicable.

## 8. Advisories (non-blocking; not rubric failures)

- **A1 — upstream metadata (Orchestrator, not the Author).** `page_start/page_end = 95–108` (`dl`, printed 65–78)
  points at the batch-training section, which contains no optimizer material; the four lessons are actually
  supported by `dl` PDF 74–75 plus `b1` 335–343. Reconcile `printed_pages`/`source_refs` so later optimizer and
  schedule notebooks are not QA'd against a slice that cannot contain the topic. No notebook change required.
- **A2 — planned forward link.** [68] → `02_training/m02_02_regularization.ipynb` resolves to the `queued` task's
  `notebook_path` (precedent: `p0_01`, `p0_07`, `m01_01`, `m09_03`, attempt-1 review). Accepted.
- **A3 — three hedged phrasings, measured for the record.** (i) [27] “This is the whole idea in six lines of output”:
  cell [26] prints 10 stdout lines, of which exactly 6 are the per-step `move per coordinate` rows — the referent is
  clear but “six printed step lines” would be exact. (ii) [24] “about ten times narrower”: measured
  `1.0312 / 0.1212 = 8.51×` (the fixture's generator factor is exactly 0.1, so this is sampling spread). (iii) [5]’s
  broadcast gotcha is inline prose rather than a `> **Watch out:**` block (result verified: `(64, 64)`); the
  lesson-level callout floor is met 22 times over. None affects a claim's correctness.

## 9. Verdict

**VERDICT: PASS** — all 10 rubric points pass. The five attempt-1 rubric-5 failures are fixed and re-measured;
a full independent re-execution reproduces every one of the 27 code-cell outputs byte-for-byte, all 22 gotchas and
all 6 exercise solutions reproduce, the four required lessons are present at full depth, the four owned gap APIs
have shape/dtype-printing toys before first use, prose is original against both the manifest slice and the book's
actual optimizer pages, artifacts/devices/links/ownership/scratch hygiene are clean, and `promoted_module`/`test_file`
are `null` so ruff/pytest and the module-vs-inline cell are N/A.

Measured runtime: **8.8 s** (`nb_tool execute --device cpu --timeout 60`; wall 10.1 s including `uv` startup).

Transition: `in_review → ready_to_integrate` with this report, `last_verified_cmd =
"qa execute+validate+stats+read-outputs+rubric"`, `last_duration_sec = 8.8`. No notebook prose/code, `src/`,
`tests/` or governance edits were made by QA; the notebook's outputs were refreshed by the required `execute` run and
QA scratch `artifacts/tmp/_qa_m02_01/` was deleted before the transition.

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 02_training\m02_01_optimizers.ipynb (kernel=llm-reasoning-lab, code=27, cells=69)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 27/27 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 and 3 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 9/9 relative links resolve |
| Rewritten link labels | **PASS** — `07_training_loop` / `04_autograd` -> **1.3 Loss, gradients, and the first learning step** / **1.0 Tensors, computation graphs, and gradients** (both M1.1 headings verified verbatim; §1.3 teaches `.zero_grad`/`.step`, §1.0 teaches `.backward`) |
| Referenced gap APIs | **PASS** — `.zero_grad`, `.backward`, `.step` (owner `m01_01_neuron_classification`, M1.1 §1.3/§1.0) each have a one-line reminder + resolving owner link in cell 0; no non-M0 referenced API |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 and 3 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

