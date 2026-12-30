# QA Review — `m08_02_diffusion` (M8.2 Diffusion Models) — attempt 3

| Field | Value |
| :--- | :--- |
| Task | `m08_02_diffusion` — M8.2 Diffusion Models |
| Notebook | `08_generative/m08_02_diffusion.ipynb` |
| Manifest | `tasks/items/m08_02_diffusion.json` (book `dl`, PDF pages 456–479, printed 426–449) |
| Reviewer | `qa-m08-02-final` (independent; `author_history[-1]` = `author-recheck-m08-02`) |
| Claim | `task_ctl.py claim --role qa` → `in_review` at 2026-12-13T00:51:40Z |
| Attempt | 3 of 3 (`attempts: 3`, `max_attempts: 3`) |
| Promoted module / test | none (`promoted_module: null`, `test_file: null`; `INTERFACES.md` — M8 notebooks promote nothing → no `ruff`/`pytest`) |
| Verdict | **PASS (10/10)** — the two previous rubric-5 blockers (cells 15 and 36) are closed and now assert only measured behaviour; all 22 `Watch out` gotchas, all 25 stdout-quoting fences, and all 4 `<details>` solutions reproduce. |

## Measured execution

```text
$ uv run python scripts/nb_tool.py execute 08_generative/m08_02_diffusion.ipynb --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\08_generative\m08_02_diffusion.ipynb in 42.9s (device=cpu, timeout/cell=60s)
WALL_CLOCK_SEC: 44.5

$ uv run python scripts/nb_tool.py validate 08_generative/m08_02_diffusion.ipynb --require-executed
PASS 08_generative\m08_02_diffusion.ipynb (kernel=llm-reasoning-lab, code=32, cells=98)
```

- Runtime **42.9 s** (nb_tool), **44.5 s** wall clock, CPU only → **PASS with ~17 s headroom**.
  It is slower than the author's 34.3 s because this review ran while three other agents were
  executing/writing their notebooks on the same CPU-only host (m08_01, m09_05, m10_01, m11_01
  mtimes fall inside the same minutes); the notebook itself is unchanged.
- 32/32 code cells executed, **0 tracebacks**, **no stderr** (every output is a `stdout` stream
  or a figure `display_data`). `torch: 2.15.0+cpu`, `device: cpu`.
- Execution counts are `1…32` in order; `nbformat` 4.5; kernelspec `llm-reasoning-lab`
  (`Python (llm-reasoning-lab)`).
- **Determinism**: an independent scratch kernel re-executed all 32 code cells in order; every
  stable printed line is byte-identical to the refreshed notebook stdout. The only moving field
  is the machine-dependent `training seconds` (21.76 saved → 28.54 in this run), which no
  Markdown cell quotes (cell 64 says so explicitly; the cell-66 fence ends at `best loss`).

## `stats --json` snapshot (after this review's execution)

```json
{
  "total_cells": 98,
  "markdown_cells": 66,
  "code_cells": 32,
  "markdown_words": 13114,
  "avg_words_nontrivial_markdown": 198.7,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 32,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "08_generative\\m08_02_diffusion.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

## 10-point rubric

| # | Check | Result | Evidence |
| ---: | :--- | :---: | :--- |
| 1 | Valid nbformat v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → PASS; 98 cells / 32 code; `nbformat 4.5`; JSON parses; 32 execution counts monotonic 1–32. |
| 2 | Clean top-to-bottom CPU run, 0 tracebacks, < 60 s | **PASS** | 42.9 s nb_tool / 44.5 s wall; 32/32 executed; `stats.tracebacks = 0`; no `stderr` outputs; deterministic across two independent runs (only the never-quoted wall clock moves). |
| 3 | All `required_lessons`, full incremental depth, no rushed tail, no stubs, no >40-line wall | **PASS** | `##` headings at cells 3, 27, 54, 73 are exactly “8.5 Forward diffusion: adding noise”, “8.6 Reverse diffusion: learning to denoise”, “8.7 The DDPM training objective”, “8.8 Sampling images from noise”, in order. Per-lesson 2,443–3,625 markdown word-tokens and 6–9 code cells (incl. starter); longest code cells 39/39/34 lines (cells 1, 11, 43) — under the 40-line ceiling and each digested by a walkthrough; `stub_markers = []`; every non-starter code cell is followed by a walkthrough. |
| 4 | `owned_gap_apis` JIT micro-lessons; `referenced_gap_apis` reminder + working link | **PASS** | “diffusion noise schedule”: cell 4 (what/why) → cell 5 (9-line `linspace`/`cumprod` toy) → cell 6 before first production use at cell 8. “timestep embedding”: 28 → 29 (13-line sin/cos toy) → 30 before module use at 32. “denoising loss”: 55 → 56 (10-line `F.mse_loss` toy) → 57 before production use at 59/65. `nn.Conv2d` reminder + link at cell 0 and again at 40; `F.mse_loss` reminder + link at cell 0. Of 10 link occurrences, 9 resolve on disk; the only missing target is the forward link to the not-yet-authored `m08_03_text_to_image.ipynb` (advisory A6). |
| 5 | Accurate walkthroughs; executed-behaviour claims match stdout; gotchas reproduce | **PASS** | 33 `text` fences: **25 quote stdout and all 25 match the refreshed output line-for-line**; the 8 unmatched are exactly the 4 ASCII diagrams (3, 27, 54, 73) and the 4 `<details>` expected outputs (26, 53, 72, 96) — the latter re-executed and byte-identical. All **22 `Watch out` callouts re-run** (table below) and reproduce. The four cells edited after the Debugger fix (15, 36, 39, 93) now assert only measured behaviour. |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + `<details>` solution | **PASS** | 8.5: cells 24–26; 8.6: 51–53; 8.7: 70–72; 8.8: 94–96. `starter_code_cells = 4` (25, 52, 71, 95 — one-line comment stubs, one per lesson); `details_blocks = 5` (4 lesson solutions + wrap-up exercise bank at 97); 4 “Key takeaway” + 4 “Try it yourself”. |
| 7 | Fresh original prose; ASCII diagrams; balanced LaTeX | **PASS** | Prose 8-gram overlap vs `dl` pages 456–479: **0 of 13,841** markdown 8-grams occur in the PDF text. Whole-notebook (including code) overlap is 2/17,176, and both are the API call `torch.randint(low=0, high=steps, size=(batch.shape[0], ...))` — a published code signature, not prose; longest common run 9 tokens. Shape/flow diagrams at cells 3, 27, 54, 73 = 4 (one per lesson, ≥ 3). Every Markdown cell’s `$`/`$$` delimiters balance (0 problems). Fidelity spot-check vs the PDF: linear β 0.0001–0.02, Eq. 10.1/10.2/10.7/10.10, σ_t = √β_t, the fast-forward jump, MSE-on-noise objective, `Diffusion(steps=1000, beta_start=1e-4, beta_end=0.02)`, batch 128, 20 epochs, `lr=1e-4`, 60,000 MNIST, attention U-Net with `channel_attention`, Figure 10-3/10-6/10-7 and exercises 10-2/10-3 all match (the notebook deliberately redesigns the book’s Deeplay attention U-Net as a tiny convolutional U-Net + sinusoidal embedding). |
| 8 | `get_artifacts_dir()`, `get_device()`, valid `FAST_DEMO` + faithful `else:`, offline | **PASS** | Fixture built/saved through `get_artifacts_dir("fixtures/m08_02_digits")` (cell 11, 1,511,205 B = 1475.8 KiB); `get_device()` + both prints in setup; 0 occurrences of `requests`/`urllib`/`http`/`hf_hub`/`download`/`open(`/absolute paths/`sys.path`/`os.chdir`/`.cuda(`; 27 `set_seed(...)` calls; `.to(DEVICE)` throughout; both figures closed with `plt.close`. `FAST_DEMO = True` (28 px, 500 steps, β_end 0.04, 480 images, batch 32, 80 epochs, 16 ch, emb 32) with a complete `else:` (1000 steps, β_end 0.02, 6000 images, batch 64, 20 epochs, 32 ch, emb 64). **`FAST_DEMO=False` executed end-to-end** on a scratch copy (below). |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md` | **PASS** | No promoted module/test (M8 self-contained per `INTERFACES.md`) → no ruff/pytest; wrap-up needs no library check. The notebook is exactly `owned_files[0]`; `08_generative/` contains only `m08_01_gans.ipynb` (mtime 2026-12-12 03:46, outside the author window) and this notebook; `tasks/requests/` is empty; no `artifacts/tmp/m08_02_diffusion/` exists. |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11 19:12 (b1/b2) and 2026-12-12 13:13 (`dl`); `AGENTS.md` 12-12 13:22, `STYLE_GUIDE.md` 12-12 23:43, `CURRICULUM.md` 12-12 13:21, `INTERFACES.md` 12-12 22:17, `pyproject.toml`/`uv.lock` 12-12 13:22, `PROGRESS.md` 13-12 06:08 — all predate the author window (2026-12-13 06:13–06:21 local). A recursive mtime scan finds no other file written in that window except unrelated concurrent-task files. QA scratch `artifacts/tmp/m08_02_qa/` was used only by this review and deleted before the transition. |

## The two previous blockers are closed (cells 15 and 36)

### B3 — cell 15 (was: false “missing slice raises” broadcast claim)

The debatable sentence is gone. The current walkthrough says only:

> “The `[:, None, None, None]` slices are bookkeeping, not decoration: `alpha_bars[t]` is a vector
> with one scale per image, shape `(B,)`, while the image tensor is `(B, C, H, W)`. Lifting the
> scale to `(B, 1, 1, 1)` pairs each image with its own scale while the multiplication broadcasts
> over the channel and both spatial axes. That is the shape contract described before this cell,
> written so the line does not depend on the batch size.”

Measured (scratch kernel, same schedule and cell-14 configuration):

- scale lift shape `(1, 1, 1, 1)`, product shape `(1, 1, 28, 28)` — as described; the un-sliced
  `(1,)` form gives the identical values, which the cell no longer claims otherwise.
- The quoted fence (5 lines) is byte-identical to the refreshed stdout of cell 14.
- The prose arithmetic checks out: `sqrt(0.078002) = 0.2793 ≈ 0.28`; theoretical last-level std
  `sqrt(0.000039 × 0.753² + 0.999961) = 0.99999 ≈ 1.0000`; `1.0443` is a single 784-pixel draw
  (sample-std SE ≈ 2.5%).

### B4 — cell 36 (was: invented “message about matrix multiplication”)

The current walkthrough says only:

> “The messages name the exact shape that arrived. `(2, 1)` is a column; `()` is a scalar with no
> dimensions at all. Both are rejected at the door because `forward` checks the rank first…”

Verified: cell 32's `forward` starts with `if t.dim() != 1: raise ValueError(...)`; cell 35 prints
exactly the three quoted `ValueError` texts (fence matches stdout). The remaining gotcha in the
cell is itself reproduced:

```text
torch.tensor([[0], [1]]).squeeze(-1)          -> shape (2,)
torch.tensor([[0]]).squeeze()                 -> shape ()
time_embed(torch.tensor([[0]]).squeeze())     -> ValueError: t must be a 1-D tensor of shape (B,), got ()
```

### Cells 39 and 93 (advisories applied by the Debugger)

- **Cell 39** — “`alpha_bars[-1]` would quietly wrap around to the *last* level”: measured
  `len(alpha_bars) = 500`, `alpha_bars[-1] = 3.8627549656666815e-05` (= the last level, not −1). Correct.
- **Cell 93** — now qualified with “In the fast branch the spacing `n_images // 8 - 10` lands one
  real image per digit from `0` to `7`”. Fast stdout: `real label spread: [0, 1, 2, 3, 4, 5, 6, 7]`,
  spacing `480 // 8 - 10 = 50`. Under `FAST_DEMO=False` the same formula yields
  `[0, 1, 2, 3, 4, 6, 7, 8]` (measured) — exactly why the fast-branch qualification is needed, and
  the qualification is correct.
- The earlier fixes (cells 9 / 20 / 60) remain measured in-code and match their quoted numbers.

## Re-run of every `Watch out` gotcha (22/22 reproduce)

| Cell | Claim (abridged) | Re-measured |
| ---: | :--- | :--- |
| 6 | `alpha_bars = 1 - betas` silently never destroys the image | `1 - betas[-1] = 0.960000` (√ = 0.9798, signal survives); `1 - betas[250] = 0.979910` vs true `0.078002` |
| 9 | keeping 500 steps with β_end 0.02 leaves `alpha_bar = 0.006353` (√ = 0.0797) | cell 8 stdout: `0.006353` / `0.0797` / `3.9e-05` — fence matches |
| 12 | skipping `unsqueeze(1)` → channel error naming the weight shape | `(480, 28, 28)` fed to the stem → `RuntimeError: Given groups=1, weight of size [16, 1, 3, 3], expected input[1, 480, 28, 28] to have 1 channels, but got 480 channels instead` |
| 20 | `high=steps+1` injects the invalid index into one batch per 15.6, and the batch dies in `q_sample` | `64 of 1000` batches; share `1-(500/501)^32 = 0.0619`; `1000/64 = 15.6`; a batch containing 500 → `IndexError: index 500 is out of bounds for dimension 0 with size 500` |
| 23 | 50 draws instead of 200: variance stays close, max mean gap “roughly doubles” | 50 draws: gap `0.4464`, var `0.9282`; 200 draws: `0.2025`, `0.9258` → ratio **2.20** (seeds 7/11/2024: 2.88/1.74/1.94) |
| 30 | `i/(half-1)` with `half = 1` “divides by zero” | `torch.arange(1)/0` → `nan` (0/0; no exception). Literally a zero denominator; wording could say “gives `nan`” (advisory A5) |
| 33 | `register_buffer` is saved in `state_dict` and moved; a plain attribute is not | `'frequencies' in state_dict` → `True`; plain `self.frequencies` → `False`, absent from `named_buffers()`. GPU half not reproducible on this CPU-only host (advisory A2) |
| 36 | `squeeze()` on `(1, 1)` collapses the batch axis into the failing scalar | shape `()` → `ValueError: t must be a 1-D tensor of shape (B,), got ()`; `squeeze(-1)` → `(2,)` |
| 39 | `alpha_bars[-1]` wraps to the last level | `3.8627549656666815e-05`; equals level 499 |
| 42 | `GroupNorm` channels must be divisible by the group count | `GroupNorm(4, 6)` → `ValueError: num_channels (6) must be divisible by num_groups (4)`; `GroupNorm(4, 10)` → same for 10; `GroupNorm(4, 8)` OK |
| 47 | 26/27 hit the same `cat` trap as 30 | `26×26` and `27×27` → `RuntimeError: Sizes of tensors must match except in dimension 1. Expected size 12 but got size 13…`; 30 → quoted “14 vs 15” message |
| 50 | one reverse step is a tiny correction (coefficient < 1/20) | `(1-α)/√(1-ᾱ) = 0.0400008 < 0.05` |
| 57 | `F.mse_loss` averages over all elements (not sum, not per-image) | cell 56 stdout `0.4375` = mean, `1.75` = sum, `identical: True` |
| 60 | same `high=steps+1` rate as 8.5 (`64 of 1000` batches of 32) | reproduced (see cell 20 row) |
| 63 | a lost channel axis broadcasts silently (loss 8.0 vs aligned 0.0, `UserWarning`) | fence matches stdout: diff shape `(2, 2, 4)`, warning text quoted verbatim, `8.0` / `0.0` |
| 66 | don’t compare losses across target scalings | qualitative; `0.0398 ≈ 1/25.2` of the `1.0044` baseline — consistent |
| 69 | `0.0031` is not “fifty times better” than `0.15` | `0.15/0.0031 = 48.4` — the ~fifty claim is self-consistent and warned against comparing |
| 76 | sampling leaves the model in `eval`; 8.7 sets `model.train()` each epoch | `model.training` `True` → `False` after `sample_images`; `"model.train()" in cells[65].source` → `True` |
| 79 | output range `-1.22…1.05` is not a failure | fence matches; no clamping in code — correct |
| 84 | `index > 1` would make two steps deterministic and change the sampler | variant differs from `index > 0`: `max |index>0 − index>1| = 0.0383`, `equal: False` |
| 87 | two runs from one noise tensor differ, so the book figure is not a reproducibility demo | cell 86 stdout `1.4782 / 0.2574 / False` — fence matches |
| 90 | oracle reconstruction is exact, so the loop algebra is right | cell 89 stdout `max |reconstruction − clean|: 0.0`, mean `0.0` |

Additional executed-behaviour statements checked (not gotcha callouts): cell 2 “half the steps
needs roughly twice the step size for the same near-zero end signal” (`500/β_end 0.04 → 3.86e-05`
vs `1000/β_end 0.02 → 4.04e-05`); cell 40 “GroupNorm behaves identically for a batch of 1 and a
batch of 32, unlike `BatchNorm2d`” (single-sample output equals the batch slice: GroupNorm `True`,
BatchNorm-train `False`); cell 40/43 shapes `28→14→7→14→28`; cell 44 “about two thirds of the
weights sit at the bottleneck” (`mid+down2+up1 = 104,800 / 157,105 = 66.71 %`); cell 72 “about six
times smaller” (`1.0044/0.1667 = 6.03`); cell 97 Exercise A (quadratic ramp’s last β is still
`0.04` = the same end point, and the quarter row differs most: `alpha_bar[125] 0.8995` vs `0.5249`);
cell 97 Exercise D (a deterministic sampler makes `torch.equal(first, second) = True`).

**One imprecision remains and is recorded as advisory, not a blocker:** cell 33 says “…the `float()`
call inside `forward` is what makes the multiplication legal: `t` is `int64` and the frequencies are
`float32`, so without the cast the angle computation would either error or silently promote to a
wider type.” Measured: `int64 * float32 → float32` with no error and identical values to the cast
form. No printed output is contradicted and the sentence is a hedged either/or, but the cast is
explicitly-typed rather than strictly required (advisory A1).

## Quoted-number cross-check (25 groups against refreshed stdout / independent recomputation)

| # | Claim (cells) | Quoted | Executed / recomputed |
| ---: | :--- | :--- | :--- |
| 1 | Setup (1 → 2) | `500 / 480`, `32 / 80 / 16 / 32`, `80 × 15 = 1200` | identical; `80*15 = 1200` |
| 2 | Toy schedule (5 → 6) | betas/alphas/alpha_bars lists, both `True` | identical; `alpha_bars[2] = 0.987794` |
| 3 | Full schedule (8 → 9) | `9997.3408`, `0.524943`, `0.078002`, `0.000039`, `3.9e-05`, `0.006353`, `0.0797` | identical; `sqrt(0.006353) = 0.0797` |
| 4 | Fixture (11 → 12) | `(480, 1, 28, 28)`, `(480,)`, `-1.0 to 1.0`, 48 each, `1475.8 KiB` | identical; 1,511,205 B / 1024 = 1475.8 KiB |
| 5 | Four noise levels (14 → 15) | means `-0.3990/-0.2824/-0.1081/-0.0154`, stds `0.7532/0.8858/0.9883/1.0443`, `label 0` | identical; theory `sqrt(0.000039·0.753²+0.999961) = 0.99999` |
| 6 | Index errors + rate (19 → 20) | both `IndexError` strings, `499`, `64 of 1000`, `0.0619`, `15.6` | identical; `1−(500/501)^32 = 0.0619`; `1000/64 = 15.6` |
| 7 | Marginal check (22 → 23) | `250`, `0.2793`, `0.2025`, `0.9258 / 0.922` | identical; SE `sqrt(0.922/200) = 0.0679`; 3·SE `0.2037`; gap `0.0038` from 1−ᾱ |
| 8 | Toy embedding (29 → 30) | frequencies `[1.0, 0.1, 0.01, 0.001]`, `(3, 8)`, 3 rows | identical; `10_000^0.25 = 10` |
| 9 | Embedding module (32 → 33) | `(4,)`, `(4, 32)`, norms `4.0`, `False`, `True` | identical; `sqrt(16) = 4` |
| 10 | Shape contract (35 → 36) | three `ValueError` strings | identical |
| 11 | Reverse step (38 → 39) | `(1, 1, 28, 28)`, `True`, `2.384185791015625e-07` | identical; prose `2.4e-07` |
| 12 | Time block (41 → 42) | `(2, 2, 14, 14)`, `(2, 32)`, `(2, 8, 14, 14)` | identical |
| 13 | Tiny U-Net (43 → 44) | two `(4, 1, 28, 28)`, `157105`, “about two thirds” | identical; hand sum `157105`; `104800/157105 = 0.6671` |
| 14 | Untrained step (49 → 50) | `0.989`, `0.1676`, `1.0111`, `0.0185` | identical |
| 15 | Loss toy (56 → 57) | `[0.25, 0.25, 1.0, 0.25]`, `0.4375`, `True`, `1.75` | identical |
| 16 | Batch prep (59 → 60) | four shapes, `1.0044`, `16 to 497`, `499`, `32 × 784 = 25088` | identical; `32*784 = 25088` |
| 17 | Broadcast (62 → 63) | `(2,1,4)`/`(2,4)`/`(2,2,4)`, warning text, `8.0`, `0.0` | identical |
| 18 | Training log (65 → 66) | `1200`, `1.1595`, `0.0479`, `0.0398`, `0.0149` | identical (wall-clock line correctly omitted) |
| 19 | Per-level loss (68 → 69) | `0.1290/1.0044`, `0.0200/1.0029`, `0.0031/1.0070` | identical |
| 20 | Sampled batch (78 → 79) | shapes, `-1.22 to 1.05`, `{499: 1.017, 375: 0.998, 250: 1.006, 125: 0.846, 0: 0.62}` | identical; cross-ref `0.729` real-digit std |
| 21 | Final-step comparison (83 → 84) | `1.4289`, `0.1226`, `False` | identical |
| 22 | Two runs (86 → 87) | `False`, `1.4782`, `0.2574` | identical |
| 23 | Oracle loop (89 → 90) | `label 0`, `0.0`, `0.0` | identical |
| 24 | Sample stats (92 → 93) | `-0.528 / 0.729`, `-0.578 / 0.655`, spread `[0..7]` | identical |
| 25 | Wrap-up (97) | every aggregate (`0.9258/0.922`, `4.0`, `157105`, `1.1595→0.0398`, `0.1290/0.0200/0.0031`, `1.017→0.62`, `0.2574`, `0.0`, `-0.578/0.655`, `-0.528/0.729`, `3.9e-05`) | all identical to stdout |

## Re-run of the four lesson solutions (all reproduce exactly)

| Cell | Solution expected output | Re-executed output | OK |
| ---: | :--- | :--- | :---: |
| 26 | `t=375 \| alpha_bar=0.003239 \| pixel std=0.9878` | identical | ✓ |
| 53 | `embedding shape: (2, 32)` / `embedding row norm: 4.0` / `values in [-1, 1]: True` | identical | ✓ |
| 72 | `low-noise model loss: 0.1667` / `low-noise zero loss: 1.0044` | identical | ✓ |
| 96 | `sample mean/std: -0.417 / 0.692` / `two samples identical: False` | identical | ✓ |

## Scratch run with `FAST_DEMO = False` (faithful `else:` branch)

A copy of the notebook with `FAST_DEMO` flipped to `False` (under `artifacts/tmp/m08_02_qa/`,
deleted afterwards) was executed end-to-end:

```text
$ uv run python scripts/nb_tool.py execute artifacts/tmp/m08_02_qa/else_branch.ipynb --device cpu --timeout 900
EXECUTED ... in 237.4s (device=cpu, timeout/cell=900s)      WALL_CLOCK_SEC: 238.6
$ uv run python scripts/nb_tool.py validate artifacts/tmp/m08_02_qa/else_branch.ipynb --require-executed
PASS ... (kernel=llm-reasoning-lab, code=32, cells=98)
```

```text
torch: 2.15.0+cpu | device: cpu
image size: 28 | diffusion steps: 1000 | images: 6000
batch: 64 | epochs: 20 | base channels: 32 | time-embedding dim: 64
signal left at the last step: 4e-05
images: (6000, 1, 28, 28) | labels: (6000,) | per-digit counts: [600, 600, ...]
trainable parameters: 626529
optimisation steps: 1880
first loss: 1.074 | last loss: 0.015 | mean of the last 10: 0.0276 | best loss: 0.0084
t in [   0,  333) | model loss=0.1033 | zero loss=1.0034
t in [ 333,  666) | model loss=0.0123 | zero loss=1.0072
t in [ 666, 1000) | model loss=0.0025 | zero loss=1.0051
frame std: {999: 1.019, 750: 1.015, 500: 0.972, 250: 0.797, 0: 0.557}
max |quiet - noisy|: 0.5239 | mean |quiet - noisy|: 0.0124 | identical: False
max |reconstruction - clean|: 0.0 | mean |reconstruction - clean|: 0.0
real label spread: [0, 1, 2, 3, 4, 6, 7, 8]
```

- **32/32 code cells executed, 0 tracebacks, 237.4 s** — the `else:` branch is real, not a stub:
  the full 1000-step / 6000-image / batch-64 / 20-epoch / 32-channel configuration runs through
  fixture, schedule, U-Net, training, per-level evaluation and five sampling experiments.
- `1880 = 20 × ceil(6000/64)` optimisation steps; `626529` parameters; the oracle reconstruction
  stays exact (`0.0`), as it must — it does not involve the weights.
- The scratch run overwrote the shared fixture with the 6000-image version (18,423.9 KiB); QA
  restored the fast fixture (1,511,205 B = 1475.8 KiB) and the notebook on disk keeps its
  `FAST_DEMO=True` outputs.

## Per-lesson structure

| Lesson | Cells | MD word-tokens | Code cells (incl. starter) | `Watch out` | Diagrams | Takeaway / Try-it | Starter | `<details>` | Max code lines |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 8.5 Forward diffusion: adding noise | 3–26 | 3264 | 8 | 5 | 1 | 1 / 1 | 1 | 1 | 39 |
| 8.6 Reverse diffusion: learning to denoise | 27–53 | 3569 | 9 | 6 | 1 | 1 / 1 | 1 | 1 | 34 |
| 8.7 The DDPM training objective | 54–72 | 2443 | 6 | 5 | 1 | 1 / 1 | 1 | 1 | 24 |
| 8.8 Sampling images from noise | 73–97 | 3625 | 8 | 6 | 1 | 1 / 1 | 1 | 2 | 23 |

Totals: 22 `Watch out` callouts, 4 ASCII diagrams, 5 `<details>` blocks, 4 starter cells,
13,114 markdown words.

## Ownership / offline / scratch audit

- Notebook exactly in `owned_files`; `08_generative/` holds only the untouched `m08_01_gans.ipynb`
  and this notebook; no stray author files under `src/`, `tests/`, `tasks/requests/`, or `books/`.
- No network calls, no absolute paths, no `sys.path`/`os.chdir`, no `.cuda()`; 27 `set_seed(...)`
  calls; tensors moved with `.to(DEVICE)`; both figures closed via `plt.close`.
- `books/` and every governance file predate the author window; the only file written during the
  author recheck window that this task could own is its notebook (and QA itself re-executed it).
- QA scratch `artifacts/tmp/m08_02_qa/` (dump, claim harness, `FAST_DEMO=False` copy) deleted before
  this report was finalized; no `artifacts/tmp/m08_02_diffusion/` exists; the fixtures directory
  holds only the restored fast fixture.

## Advisories (non-blocking)

1. **Cell 33 dtype sentence** — “the `float()` call … makes the multiplication legal … without the
   cast the angle computation would either error or silently promote to a wider type”: measured
   `int64 * float32 → float32` with no error and values identical to the cast form. The cast is
   explicit typing, not a legality requirement; consider “without the cast PyTorch would silently
   promote the integer tensor to `float32`”. No printed output is contradicted.
2. **Cell 33 GPU clause** — “a plain `self.frequencies` … would fail the first time a GPU model
   embedded a timestep” cannot be reproduced on this CPU-only host; the buffer half was verified
   (`'frequencies' in state_dict` → `True`, plain attribute absent). Standard PyTorch semantics.
3. **Cell 44** — “the `assert`-free `torch.cat` would still run — it would just produce blurrier
   predictions” is a hypothetical about removing the skips; the clause is vague (removing the
   skips removes the `cat`), no measurable claim.
4. **Cell 81** — “trained for a thousand steps rather than the book’s twenty epochs on sixty
   thousand images” compares steps with epochs; the book’s 20 epochs at batch 128 × 60,000 images
   is ≈ 9,380 steps. Prose only.
5. **Cell 30** — “with `half = 1` the second one divides by zero” measured as `nan` (0/0) rather
   than an exception; “gives `nan`” would be more literal.
6. **Forward link** — cell 97 links `m08_03_text_to_image.ipynb`, which does not exist yet
   (`m08_03` still queued); same convention as other modules’ forward links.
7. **Runtime** — 42.9 s here vs the author’s 34.3 s (concurrent CPU load from other agents’ runs);
   still 17 s inside the 60 s budget.

## Transition

10/10 rubric points PASS. Transitioning `in_review` → **`ready_to_integrate`** with this report
attached, `verified_cmd "qa execute+validate+stats+rubric"`, duration 42.9 s.

## VERDICT: PASS
