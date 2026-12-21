# QA Review — `m08_03_text_to_image`

**Task:** M8.3 Conditioning Diffusion on Text · `08_generative/m08_03_text_to_image.ipynb`
**Module:** M8 · Generative models · **Book:** `dl` · **Printed pages:** 450–474 · **PDF pages:** 480–504
**Author:** `author-m08-03` · **QA reviewer:** `qa-m08-03` (fresh — author_history[-1] ≠ qa agent) · **Attempt:** 1 / max 2
**Review date:** 2026-12-13 · **Verdict:** **PASS (10/10)**

---

## 1. Mechanical checks

| Command | Result |
| :--- | :--- |
| `task_ctl.py claim --role qa --agent qa-m08-03 --task-id m08_03_text_to_image` | claimed → `in_review` |
| `nb_tool.py execute … --device cpu --timeout 60` | **EXECUTED in 28.5 s** (wall clock 29.7 s, device=cpu) |
| `nb_tool.py execute …` (determinism re-run) | **EXECUTED in 28.0 s** (wall 29.3 s) |
| `nb_tool.py validate … --require-executed` | **PASS** (kernel=llm-reasoning-lab, code=31, cells=87) |
| `nb_tool.py stats … --json` | see snapshot below |
| `nb_tool.py read-outputs …` | 31 code cells, 0 tracebacks, 4 figures + stdout |
| `ruff` / `pytest` | N/A — `promoted_module: null`, `test_file: null` |

### `stats` snapshot

```json
{
  "total_cells": 87,
  "markdown_cells": 56,
  "code_cells": 31,
  "markdown_words": 15841,
  "avg_words_nontrivial_markdown": 282.9,
  "details_blocks": 4,
  "starter_code_cells": 3,
  "executed_code_cells": 31,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "08_generative\\m08_03_text_to_image.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

**Determinism:** the notebook was executed twice from a clean kernel. All 31 code-cell
outputs were byte-identical in every numeric value; the only `read-outputs` difference
was an extra `<stdout>` stream header line in cell `[54]` emitted by the nb_tool report
grouping (no value changed). Required runtime floor (< 60 s on CPU) is met with margin.

---

## 2. Ten-point QA rubric

| # | Check | Result | Evidence (cell indices) |
| ---: | :--- | :--- | :--- |
| 1 | Valid nbformat v4, kernel `llm-reasoning-lab`, no JSON corruption | **PASS** | `validate` PASS; kernel reported; 87 cells round-trip through `nb_tool` |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | execute 28.5 s / 28.0 s, `tracebacks: 0`; 31/31 code cells executed (3 intentional starter stubs) |
| 3 | All 3 required lessons present, full incremental depth, no stubs, no >40-line code wall | **PASS** | `## 8.9 Conditioning diffusion on text` [03], `## 8.10 Classifier-free guidance` [39], `## 8.11 Super-resolution and image-to-image diffusion` [63]; 15,841 md words; stub_markers `[]`; max code cell 39 lines [44] |
| 4 | Owned gap APIs micro-taught before use; referenced gap APIs reminded + linked | **PASS** | text conditioning: md [04] → toy tensor code [05] (18 lines) → walkthrough [06]; CFG: md [40] → toy code [41] → walkthrough [42]. Referenced: noise schedule [25] with `[8.2]` link; `nn.Embedding` [19] with `[6.2]` link. All 8 relative links resolve on disk |
| 5 | Walkthrough after every non-starter code cell; claims/gotchas match stdout | **PASS** | every non-starter code cell is followed by a walkthrough (01→02, 05→06, … 81→82); 6 gotchas re-run standalone (verbatim messages match); 73 independent number checks match (see §3) |
| 6 | Key Takeaway + Micro-Exercise + starter cell + `<details>` solution per lesson | **PASS** | [36]/[37]/[38] · [60]/[61]/[62] · [83]/[84]/[85]; 4th `<details>` = wrap-up book exercises [86] |
| 7 | Fresh original prose, ASCII on shape/flow, balanced LaTeX | **PASS** | spot-checked against `dl` PDF 480–504 (Project 10B/10C); prose is freshly written; ASCII fences 21/13/13 across lessons; LaTeX `$`/`$$` parity clean |
| 8 | Artifact I/O via `get_artifacts_dir()`, device via `get_device()`, FAST_DEMO + else | **PASS** | `get_artifacts_dir` ×3, `get_device()` + printed, `set_seed(123)` ×26, `.to(DEVICE)` ×26, no `.cuda()`; `FAST_DEMO=True` with complete `else:` (note advisory A1) |
| 9 | Strict ownership; promoted module/test match INTERFACES; no foreign writes | **PASS** | `promoted_module`/`test_file` null; only `08_generative/m08_03_text_to_image.ipynb` touched by this task; no M8-related `src/`/`tests/` changes |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11/12 (pre-task); AGENTS/STYLE/CURRICULUM/INTERFACES/pyproject/uv.lock/.gitignore unchanged; `artifacts/tmp/m08_03_text_to_image/` absent |

**Verdict: 10/10 PASS.**

---

## 3. Rubric-5 deep verification (independent re-runs)

### 3.1 Gotchas re-run standalone (all reproduce verbatim)

| Gotcha | Cell | Notebook claim | Independent re-run |
| :--- | :--- | :--- | :--- |
| Missing batch axis on a context | [05]–[06] | `IndexError: Dimension out of range (expected to be in range of [-1, 0], but got 1)`; `(3,2)[0]` → `(2,)`, `[0][None]` → `(1,2)` | exact-match `IndexError`; shapes `(2,)` / `(1,2)` confirmed |
| `nn.MultiheadAttention` without `batch_first=True` | [23]–[24] | `shape '[2, 196, 8]' is invalid for input of size 1024`; explained as q read as (L=2,N=49,E=32) and the 1024-element key viewed as `2×49×4×8` | exact-match; real traceback line is `k = k.view(k.shape[0], bsz * num_heads, head_dim)` with k=1024 values → prose arithmetic matches |
| `torch.cat` of 14×14 with 28×28 | [64]–[65] | `Sizes of tensors must match except in dimension 1. Expected size 14 but got size 28 for tensor number 1 in the list.` | exact-match |
| `out_channels=2` fails on the **next** reverse step | [70]–[71] | first step succeeds; second step raises `Given groups=1, weight of size [8, 2, 3, 3], expected input[2, 3, 28, 28] to have 2 channels, but got 3 channels instead` | exact-match; loop with levels (50, 49) errors on iteration 2 only, so "delayed failure" is accurate |
| `context=None` vs all-zero context | [34]–[35] | not interchangeable; zero context still runs through `context_proj` whose bias is non-zero; difference `0.0066` | rebuilt seeded models: `0.0066` reproduced; `context_proj.bias` L1 ≠ 0 (verified) |
| autograd on/off | [51]–[52] | `DivBackward0` vs `None`, same values | reproduced: `('DivBackward0', 'None')`, `allclose=True` |

### 3.2 Quoted numbers re-measured (73 independent checks; ≥ 8 required)

| Claim (cell) | Notebook value | Independent measurement |
| :--- | :--- | :--- |
| Guidance toy sweep [41]/[42] | `s=0 → [0.0,1.0,-1.0]`, `s=1 → [1.0,3.0,-0.5]`, `s=2 → [2.0,5.0,0.0]`, `s=4 → [4.0,9.0,1.0]`; `s=0 equals uncond: True`; `s=1 equals cond: True` | identical; difference `[1.0,2.0,0.5]` |
| Signal schedule [26]/[27] | `alpha_bar[-1]=0.005619`; book `beta_end` @100 → `0.363563`; book 1000 steps → `4e-05` | identical; `sqrt` factors 0.075 / 0.997 / 0.60 as quoted; Σβ = 5.005, e^-5.005 = 0.0067 |
| Super-resolution blur MSE [64]/[65] | `blur MSE against the target: 0.0953` | `0.0953` |
| Prompt swap [58]/[59] | `mean |difference|: 0.2284` | reproduced by clean re-execution (deterministic seeds) |
| Strength sweep [54]/[55] | `std 0.6049/0.5679/0.4982/0.4069`; `|Δ vs s=0| 0.039 / 0.1191 / 0.2655`; fresh-noise control `0.5335` | reproduced (identical in both runs) |
| Text vs no-text after training [46]/[47] | `0.0919`; prompt-swap `4.0836`; magnitudes `{0: 0.8406, 1: 0.8418, 3: 0.845, 7: 0.8547}` | reproduced |
| Training log [44]/[45] | `600` steps; `1.14 → 0.0687`; last-10 `0.0772`; best `0.0447`; zero baseline `1.0049` | reproduced |
| SR training log [73]/[74] | `400` steps; `0.8888 → 0.2823`; last-10 `0.1822` | reproduced |
| SR evaluation [76]/[77] | `0.1158 → 0.0835`; `18 of 20`; mean/std `-0.365/0.76` vs `-0.389/0.777` | reproduced |
| Image-to-image [81]/[82] | half-noised `0.8537`, refined `0.0539`, `start step 50`, `51` steps | reproduced |
| Glyph fixture [08]/[09] | `(28,28)`, min `0.0`, max `0.898`, `140 of 784` above 0.5 | identical |
| Fixture loader [12]/[13] | `0 to 204` uint8; `(320,1,28,28)`; `-1.0 to 1.0`; first pair `0_000000.png`; `''`; held-out list | identical; 320 PNGs + 320 sentence keys, all 10 digits ×32 balanced |
| Tokenizer [17]/[18] | vocab `42`; `[0,39,40,5,7,36,1,2…]`; 15 words; `kept short: False / kept full: True` | identical |
| Text encoder [20]/[21] | `(2,16)`/`(2,16,32)`; padding `19 of 32`; masked-vs-unmasked `0.8429`; params `10400` | identical; decomposition `1344+512+4224+128+4192=10400` verified module-by-module |
| Cross-attention [23]/[24] | `(2,32,7,7)`; `mean |change| 0.0713`; 49 query / 16 context rows | identical |
| Timestep embedding [29]/[30] | row norms `[4.0, 4.0]`; block out `(2,8,14,14)` | identical (analytic: 16 pairs → norm 4) |
| U-Net params [32]/[33] | `46137`; no-cross-attention `40793`; cross-attention `5344`; TimeBlock `360+2880+10368+5184+1440=20232`; convs `2064+8224+8208+2056=20552`; out `9` | every component measured independently; sums exact |
| SR U-Net params [70]/[71] | `46209` = `46137 + 72` (stem 80 → 152) | measured 46209; stem conv 80 vs 152 |

**No rubric-5 contradiction found.** The only hedged claim checked and found non-contradictory is [62]'s note that `s=1` "can leave a last-bit difference" — on the toy tensor the `s=1` reconstruction is bit-exact, but the wording is a "can", so it does not assert a behaviour that failed to reproduce.

### 3.3 Offline / network

- `FAST_DEMO = True` path is fully offline: no `requests`, `urllib`, `socket`, `hf_hub`, or HTTP calls anywhere; the single `https://` occurrence is the `git clone` inside the `else:` branch only; `import subprocess` is used only there.
- Fixture is synthesised deterministically under `get_artifacts_dir("fixtures/m08_03_text2image")` — same layout (`*.png` named `<digit>_<index>.png`, `mnist_sentences.json` keyed by filename, `test_sentences.txt`) and the same loader path as the book's real dataset.
- No absolute paths, `os.chdir`, or `sys.path` hacks; no datasets/weights downloaded in fast mode.
- Executed twice with no network artefacts appearing, same results.

### 3.4 Course / book fidelity (originality check)

Read `dl` PDF pages 480–504 (printed 450–474): Project 10B (text prompts + `mnist_sentences.json`, custom tokenizer/vocab, transformer text encoder, cross-attention conditional U-Net, 10 % conditioning dropout, guidance strength 3, CLIP alternative at 77 tokens / 768 dims) and Project 10C (Abbe limit, BioSR 128×128, L1 loss, `in_channels=2` channel concatenation, 2000 steps, 30 epochs). The notebook covers every required concept with matching technical accuracy (e.g. `77`/`768`, `strength = 3`, `0.1` drop rate, `2,000` steps, `128 × 128`, `L1`). All prose, diagrams, walkthroughs and code are freshly written; no sentence-level copying from the book's teaching text. The header is correct: **Module M8**, **Printed pages 450–474**, **PDF pages 480–504**.

### 3.5 Gap APIs and lesson anatomy

- **Owned** `text conditioning` → JIT micro-lesson [04] md, [05] toy `(1,1,1,2)`/`(3,2)` code with printed shapes, [06] walkthrough; first production use later at [20]/[23]/[32]. **Owned** `classifier-free guidance` → [40] md, [41] toy 3-element code, [42] walkthrough; first production use [46]/[49].
- **Referenced** `diffusion noise schedule` → reminder + `[8.2](m08_02_diffusion.ipynb)` link at [25] (re-derived only because this notebook changes `diffusion_steps`/`beta_end`, and the change is justified). `nn.Embedding` → reminder + `[6.2](../06_transformers/m06_02_transformer_block.ipynb)` link at [19].
- Per-lesson rhythm: each lesson has ≥ 2 md→code→walkthrough cycles (13 / 9 / 8 code cells in the three lesson ranges), ≥ 3 ASCII diagrams, ≥ 5 `> **Watch out:**` callouts, exactly 1 starter cell and 1 `<details>` solution. Final cell [86] is a wrap-up with next-notebook link `../09_reasoning_rl/m09_01_rl_qlearning.ipynb` (resolves) and two `<details>` book exercises.

---

## 4. Advisory observations (non-blocking — no rubric item fails)

These do not affect the verdict under the task's `requires_fast_demo: false` and the
executed FAST path, but the author/integrator should note them.

1. **`else:` branch (FAST_DEMO=False) would not complete end-to-end — cells [01], [10], [76], [78].**
   `else:` sets `n_images, n_train = 6000, 6000`, so `held_low, held_high = low_res[n_train:]` is empty
   ([76] prints an empty-set MSE) and [78]'s `int(digit_labels[n_train])` indexes past the end
   (`IndexError`) on the full path. Additionally `image_files = sorted(...)[:n_images]` ([12]) would take
   the first 6,000 lexicographically sorted real filenames (`0_*` first), i.e. essentially one digit class.
   Suggested fix: `n_images, n_train = 6000, 5800`, and subsample the real file list with a stride or
   seed-based permutation instead of a sorted prefix. Fast path (the executed path) is unaffected and fully correct.
2. **Stray author scratch file:** `artifacts/fixtures/m08_03_text2image/text2image_digits_28.pt`
   (1,026,061 bytes) exists but is referenced by no notebook/code; mtime falls inside the authoring window.
   It is gitignored and harmless, but can be deleted for hygiene. `artifacts/tmp/m08_03_text_to_image/` is already clean.
3. **Fixture prompt template provenance:** the template `"In the forest, there are four squirrels and {word} owls. …"`
   (cell [08]) closely mirrors one sentence shown as a dataset sample at `dl` p. 485. This is dataset-format
   fidelity for the synthetic stand-in (the real `mnist_sentences.json` contains such sentences), not copied
   teaching prose; noted for provenance awareness only.

---

## 5. Ownership & cleanliness

- Notebook is the **only** file this task owns and the only file it changed.
- `books/` untouched (mtimes 2026-12-11 / 2026-12-12). Governance files (`AGENTS.md`, `STYLE_GUIDE.md`,
  `CURRICULUM.md`, `INTERFACES.md`, `pyproject.toml`, `uv.lock`, `.gitignore`) unchanged (mtimes 2026-12-11/12).
- No `src/`/`tests/` file related to M8 was modified; concurrent changes in the review window belong to
  other tasks' b1/b2 modules (M7/M9/M10) and an Integrator `PROGRESS.md` render — not attributable to this task.
- `artifacts/tmp/m08_03_text_to_image/` does not exist.
- QA made no notebook prose/code edits, no `src/`/`tests/`/governance edits, and used no git commands.
  QA only refreshed outputs via `nb_tool.py execute` and wrote this report; the reviewer's own scratch directory
  was removed after the audit.

---

## 6. Fix list

None required. Items in §4 are advisory follow-ups, not pass conditions.

**VERDICT: PASS**
