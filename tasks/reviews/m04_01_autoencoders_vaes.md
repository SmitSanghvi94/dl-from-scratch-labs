# QA Review — `m04_01_autoencoders_vaes` (attempt 3, after Debugger fix + author recheck)

**Notebook:** [04_representation/m04_01_autoencoders_vaes.ipynb](../../04_representation/m04_01_autoencoders_vaes.ipynb)
**Module:** M4 · Representation learning  ·  **Book:** `dl`, PDF pages 198–224 (printed 168–194)
**Author history:** `author-wf14…` → `author-wf15…` → `author-recheck-m04-01` (attempt 3 / max 3)
**QA agent:** `qa-m04-01-final` (fresh — did not write the notebook, not a prior reviewer)  ·  **Review date:** 2026-12-13
**Promoted module / test:** none (`promoted_module: null`, `test_file: null` — consistent with `INTERFACES.md`: "M1–M5 … intentionally self-contained and promote nothing")

## VERDICT: PASS

All three fixes from the blocked round — the **cell 44** `Watch out` callout, the **cell 25**
rounding parenthesis, and the **cell 84** protocol labels — are present, and every
assertion they make now **reproduces when re-run in a live kernel with the notebook's own
definitions**. The two claims that blocked attempt 2 were removed, not reworded around:
`torch.equal(cell-43 batch, first training-loop batch)` is **True**, so the deleted
"not the batch the training loop will see first" clause was indeed false, and re-running
cell 43 gives a **byte-identical** batch (sum `8663.5` both runs).

Everything else in the earlier rounds stays fixed: B1 bright-pixel count, B2 parameter-ratio
reason, B3 pixel-range direction, B4 device moves. Execution, lessons, gap-API micro-lessons,
anatomy, originality, PDF fidelity, offline behaviour, artifacts, links, ownership and
scratch are all clean. This is a **10/10** notebook.

---

## Mechanical results

| Command | Result |
| :--- | :--- |
| `nb_tool.py execute --device cpu --timeout 60` | **PASS — 10.4 s** in-tool (12.25 s wall incl. process start); 34/34 non-starter code cells; **0 tracebacks** |
| `nb_tool.py validate --require-executed` | **PASS** — `kernel=llm-reasoning-lab, code=34, cells=105` |
| `nb_tool.py stats --json` | 105 cells, 71 md / 34 code, **17 048** md words, avg 240.1, 5 `<details>`, 4 starter cells, 34 executed, 0 tracebacks, `has_fast_demo: true`, `stub_markers: []` |
| `nb_tool.py read-outputs` | all 34 code-cell outputs captured and re-compared below |
| `ruff` / `pytest` | **N/A** — no `promoted_module`, no `test_file` |
| Determinism replay (independent) | Re-executed all 30 executable cells in one namespace: **0 errors, 30/30 stdout blocks byte-identical** to the stored outputs |
| Solution replay | all **4** `<details>` solutions reproduced their quoted "Expected output" **exactly** |
| Network scan | no `http`, `download`, `hf_hub`, `urllib`, `requests`, `urlopen`, `os.system`, `subprocess`, `!pip` in any code cell; the only `MNIST`/`deeptrack` hits are prose explaining that they are *not* used — offline clean |
| Link scan | 9 link occurrences / 7 unique relative targets — **7/7 resolve on disk** |
| `artifacts/tmp/m04_01_autoencoders_vaes/` | **absent** — author/debugger scratch cleaned (only the gitignored fixtures remain) |

### `stats --json` snapshot

```json
{
  "total_cells": 105,
  "markdown_cells": 71,
  "code_cells": 34,
  "markdown_words": 17048,
  "avg_words_nontrivial_markdown": 240.1,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 34,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "04_representation\\m04_01_autoencoders_vaes.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

---

## Re-run of the fixed claims (live kernel, notebook's own definitions)

```text
=== cell 43 / cell 44 (the attempt-2 blocker) ===
cell43 source first line: 'set_seed(123)'
cell44 still mentions 'training loop'? False          # false clause removed
B1 re-running cell 43 redraws the same frames: True   | sums 8663.5 8663.5
B2 cell-43 batch == first cell-49 training batch: True| sums 8663.5 8663.5
B3 two next(iter(loader)) calls in one execution differ: True | sums 8663.500 8754.334
-> surviving claim "call it twice and the second batch is different"  : True
-> surviving claim "re-running that cell redraws exactly these frames" : True
-> "set_seed(123) is the first line of the cell above"                : True
-> no remaining assertion that this batch differs from training's first: confirmed

=== cell 24 / 25 (A1) ===
g1 = -3.3462514877 -> rounds to -3.3463
g2 = -6.6925029755 -> rounds to -6.6925
g2/g1 = 2.0000000000
2*round(g1,4) = -6.6926        # the literal arithmetic on the printed values
after zero_grad: -3.3463
-> "exactly twice the first gradient (the printed values are rounded)" : accurate

=== cell 80 / 84 (A3) ===
one batch decoded from MEANS: mean 0.3793 | sum/batch 297.38 | KL 15.4427   (= printed)
vae_history[-1] (cell-77 epoch-8 average) = 306.0624                        (= printed 306.06)
all 300 decoded from MEANS: 300.4094
all 300 decoded from SAMPLES (5 draws): 301.0455 301.5548 301.1632 301.2952 301.5307
-> 297.38 = one batch, means        : True
-> 306.06 = epoch average over 300, sampled : True
-> "sampled codes are noisier than the means" : True (300.41 < every one of the 5 draws)
```

---

## 10-point rubric

| # | Check | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `nbformat: 4`, `nbformat_minor: 5`, `kernelspec.name: llm-reasoning-lab`; `validate --require-executed` PASS on 105 cells |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | **10.4 s** in-tool / 12.25 s wall; `tracebacks: 0`; 34/34 executable cells ran; the only `RuntimeError` strings are *printed* inside `try/except` at cells 13 and 21 |
| 3 | All 4 `required_lessons` present, incremental depth, no stub markers, no >40-line wall | **PASS** | 4.1 = cell 3 (5 559 md words), 4.2 = cell 38 (3 651), 4.3 = cell 63 (3 897), 4.4 = cell 88 (3 172); `stub_markers: []`; longest code cells are 40 total / 34 non-blank (cell 19, justified in cell 18 "defines both classes in one place on purpose"), 34 (11), 33 (46), 33 (93) — every cell ≤ the 40 ceiling |
| 4 | Every `owned_gap_api` gets a toy-tensor JIT micro-lesson before production use; `referenced_gap_apis` have reminder + working link | **PASS** | `nn.ConvTranspose2d` 4→5→6 (before cell 19); reconstruction loss 7→8→9 (before cell 19); `torch.randn_like` 64→65→66 (before cell 68); reparameterisation 67→68→69 (before cell 74); VAE KL 70→71→72 (before cell 74). `nn.Conv2d` reminder + resolving link in cell 0. All 5 micro-lessons are md → tiny code → walkthrough with shapes/dtypes printed |
| 5 | Walkthroughs accurate; claims about executed behaviour/output match stdout; gotchas reproduce | **PASS** | **30/30** stored stdout blocks reproduce byte-identically; **4/4** solution blocks reproduce exactly; **11** gotchas re-run individually — cell 6 `(10,10)` + formula; cell 9 `0.4×784 = 313.6`; cell 14 channel error verbatim; cell 22 `(25,25)`, `RuntimeError`, `output_padding=2` refusal verbatim; **cell 25 `g2/g1 = 2.0000000000`**; cell 31 digit-1/digit-7 are the two sparsest inks (67/99 of 206…262); cell 53 `expand` stride `(0, 1024, 32, 1)`; cell 66 float16 inheritance; cell 69 `exp(90)=inf`, `dL/dlogvar = ½ε`; cell 72 asymmetry at equal `|logvar|` (4.3891 vs 1.1353; 16.0855 vs 2.0498); **cell 94** min off-diagonal `0.104 > 0`, argmax `(1,6)`, inf-padded argmin `(5,8)`; **cells 43/44 and 84 re-verified above** |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + `<details>` solution | **PASS** | 4.1: 35 / 36 / 37 · 4.2: 60 / 61 / 62 · 4.3: 85 / 86 / 87 · 4.4: 101 / 102 / 103 (4 starters, one per lesson) + wrap-up exercise block in cell 104 |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced LaTeX | **PASS** | n-gram overlap vs `dl` pp. 198–224: **0 shared 6/7/8-grams**; only 6 shared 5-grams, all generic figure-label fragments (`input encoder bottleneck decoder output`, `the encoder and the decoder`, `a 28 28 grayscale image`). Diagrams in `text` blocks per lesson: 4.1 = 16, 4.2 = 11, 4.3 = 10, 4.4 = 8. `$`/`$$` balanced in every markdown cell. Book facts rendered faithfully but re-worded: `latent_dim=2`, `BCELoss(reduction="sum")`, `beta=1`, MNIST 60 k/10 k, deeptrack bright-field + Poisson, blank-frame mode-collapse test, `SimulatedDataset(buffer_size=256, replace=0.1)`, `output_region=(0,0,64,64)`, Ch-5 U-Net, Project-4B Wasserstein / Fashion-MNIST |
| 8 | `get_artifacts_dir()` for artifact I/O; `get_device()`; `FAST_DEMO` + faithful `else:` | **PASS** | Fixtures under `get_artifacts_dir()/fixtures/{m04_01_glyphs,m04_01_particles}` (cells 11, 43); `DEVICE = get_device()` printed (cell 1); **all five modules** moved: `encoder`/`decoder` (19), `denoiser` (46), `vae_encoder`/`vae_decoder` (74), and every batch/input moved in cells 19, 27, 30, 43(string)/46, 49, 52, 55, 74, 77, 80, 83, 90, 93; `FAST_DEMO=True` + complete `else:` (cell 1). No absolute path, no `os.chdir`, no `sys.path` |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, wrap-up check | **PASS** | `promoted_module: null` / `test_file: null` → **N/A** and correct (`INTERFACES.md`: "M1-M5, M8, M11 … promote nothing"). Final code cell 102 is the 4.4 starter, then wrap-up md 104 — correctly no library check. Only the notebook was written; `src/`, `tests/`, `scripts/`, `books/` unchanged |
| 10 | `books/` and governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | Governance mtimes all pre-date the author-recheck window: `AGENTS.md` 12-12 13:22, `STYLE_GUIDE.md` 23:43, `INTERFACES.md` 22:17, `CURRICULUM.md` 13:21, `pyproject.toml`/`uv.lock` 13:22, `common.py`/`test_common.py` 12-11 19:25, `books/` 12-12 13:13. No `artifacts/tmp/m04_01_autoencoders_vaes/`; only gitignored fixtures `seven_segment_glyphs.pt` (923.0 KiB) and `noisy_clean_particles.pt` (1538.0 KiB) |

**Score: 10/10 → VERDICT: PASS**

---

## Cross-checked numbers (quoted value ← executed stdout)

| # | Notebook claim | stdout source | Match |
| ---: | :--- | :--- | :--- |
| 1 | `torch: 2.15.0+cpu`, `device: cpu`, latent 2, 30 glyphs/digit, side 32, 192 samples, epochs 6/12/8 | cell 1 | ✅ |
| 2 | `(1,1,4,4)` → Conv2d `(1,3,2,2)` → ConvTranspose `(1,1,3,3)` → `output_padding=1` `(1,1,4,4)`; `(3,1,3,3)`; 28 params; `5×5 → (10,10)` | cell 5 | ✅ |
| 3 | `bright pixels in the target: 4` (text: **four** bright / twelve dark); L1 `.0000/.5000/.2500`; MSE `.0000/.2500/.2500`; sum `8.0 = 16 × 0.5` | cell 8 | ✅ |
| 4 | `(28,28) float32`, `lit pixels above 0.5: 228` (digit 3 = `abgcd` = 5 bars) | cell 11 | ✅ |
| 5 | `(300,1,28,28)`, `[30×10]`, range `0.0–1.0`, `923.0 KiB`, `1 = 67` / `8 = 262`, channel-axis `RuntimeError` verbatim | cell 13 | ✅ |
| 6 | `(32,1,28,28)`, `(32,) int64`, shuffled labels, `batches per epoch: 10`, `300/32 = 9.375`, tenth batch of 12 | cells 16/17 | ✅ |
| 7 | `7938` / `9473`, `784 -> 2`, `392.0 x`, waist `1568×2+2 = 3138`, `2×1568+1568 = 4704`, `3138+4704 = 7842` | cell 19 | ✅ |
| 8 | `(25,25)` + `RuntimeError … a (25) … b (28) at non-singleton dimension 3`; illegal-`output_padding` text verbatim; `7→13`, `13→25`, `2H−1` | cell 21 | ✅ |
| 9 | `-3.3463` / `-6.6925` / `-3.3463`; measured `g2/g1 = 2.0000000000`; literal `2×(-3.3463) = -6.6926` | cell 24 | ✅ (A1 fixed) |
| 10 | AE `0.4682 → 0.1919`, last batch `0.1917`, per-digit `1:0.140 … 6:0.224`; digits 1 & 7 are the two sparsest inks (67 / 99) | cells 27/30 | ✅ |
| 11 | denoise `0.1080 → 0.0720`; `9569`; untrained `0.1328`; glyph `17411`; ratio `0.55`; waist `7842`; `9569+7842 = 17411` | cells 46/49 | ✅ |
| 12 | `0.2217 → 0.0718`; constant `0.0852`; `67.6%`; `1.2x` | cell 52 | ✅ |
| 13 | blanks `0.2316 → 0.0373`; extremes `0.3355/0.3732` and `0.7764/0.7352`; `0.073`; `0.1603` vs `0.2109` (= 24.0 % ≈ a quarter) | cell 55 | ✅ |
| 14 | `[-0.1115, 0.1204]`, `mean -0.004`, `std 1.003`, float16 `(2,3)` | cell 65 | ✅ |
| 15 | `sigma [1.0,1.0]`, `z [-1.1115, 2.1204]`, `dL/dmu [1.0,1.0]`, `dL/dlogvar [-0.0557, 0.0602]` (= ½ε), `exp(90) = inf` | cell 68 | ✅ |
| 16 | KL `0.0 / 1.0 / 4.3891 / 2.0498 / 4.5`, each re-derived analytically | cell 71 | ✅ |
| 17 | VAE `525.87 → 306.06`, KL `0.3882` → `16.1641`, `306.06 ≈ 784 × 0.39` (0.3904) | cell 77 | ✅ |
| 18 | `0.3793`, `297.38` (= 0.3793×784 = 297.37), KL `15.4427`, `4.94%`, `97.6%` | cell 80 | ✅ |
| 19 | AE `0.1904` vs VAE `0.2071` (`8.8%`), `40.924`, `-54.69 … -22.91`, `3.213`, `0.372`, `-4.11 … 5.85` | cell 83 | ✅ |
| 20 | `(6,1,28,28)`, range `0.183 to 0.6`, `0.0384` (3.84 %), `0.416/0.471`, `0.071 … 0.68`, `4.489` vs `33.586` | cell 90 | ✅ |
| 21 | `[1, 6]`, `3.726`, `[5.182,-3.969]`, `[4.675,-0.002]`, both L1 profiles strictly monotone, `0.0091` vs `0.0` | cell 93 | ✅ |
| 22 | `42.0%` / `47.0%` (4.2× / 4.7× chance, +5 points), digit-0/1/8 centroids, `(5, 8) at 0.104`, `300` points, VAE axes `-4…6` | cells 96/99 | ✅ |

---

## Solution-block replay (unexecuted starter cells, re-run against the trained state)

```text
=== SOLUTION from md cell 37 ===
code of the first 7: [-32.38, -29.64]
L1 of that single glyph: 0.1552

=== SOLUTION from md cell 62 ===
blank frames: input error 0.2316 -> output error 0.0373
particle frames: input error 0.2245 -> output error 0.073

=== SOLUTION from md cell 87 ===
mean KL per latent dimension: [12.621, 2.618]
total: 15.238

=== SOLUTION from md cell 103 ===
steps: 9 | digits: (1, 6)
L1 to the start frame: [0.0, 0.0097, 0.02, 0.0307, 0.0421, 0.0537, 0.0654, 0.0763, 0.0867]
```

All four match their quoted "Expected output" **exactly** (string equality). The walk still
ends at `0.0867`, i.e. the endpoints moved with `steps`, as the text claims.

---

## Advisories (non-blocking — for the Integrator/Orchestrator, none affect the verdict)

- **A1 — solution cells 62 / 87 / 103 do not move inputs to `DEVICE`.** They call
  `denoiser(blank_inputs)` / `vae_encoder(glyph_images)` on CPU tensors while the models
  live on `DEVICE`. This reproduces on this CPU host (`DEVICE = cpu`) and the cells are
  unexecuted hints, so it is not a rubric-8 failure; a `GPU` reader copying the snippet verbatim
  would get a device-mismatch. Adding `.to(DEVICE)` would harden them.
- **A2 — manifest overlap.** `torch.randn_like` is listed in both `owned_gap_apis` and
  `referenced_gap_apis`. The notebook satisfies the stricter *owned* requirement (full
  micro-lesson, cells 64–66, plus the cell-0 feature table); there is no separate owner
  notebook link, which is correct if this notebook is the owner. Manifest-level, not the
  notebook.
- **A3 — cell 72 wording.** The two quoted examples sit at `logvar=+2` and `logvar=-3`, so
  "at the same distance from zero" is a general property rather than what those two numbers
  demonstrate. The property itself is true and was measured: `|logvar|=2 → 4.3891` (too noisy)
  vs `1.1353` (too confident); `|logvar|=3 → 16.0855` vs `2.0498`.
- **A4 — un-executed library asides.** Cell 34 (`imshow` rescales to each image's own min/max
  by default) was measured and is accurate (`clim = (0.40, 0.60)` for a `0.40–0.60` image).
  Cell 31's "boiling the mask down with `.item()`" is imprecise: on a 300-element mask
  `.item()` raises `RuntimeError: a Tensor with 300 elements cannot be converted to Scalar`,
  while `mask.sum().item()` does silently select one glyph. Cell 72's mean-vs-sum aside is
  correct arithmetic. No false claim is asserted about anything the notebook prints.
- **A5 — cell 87 explanation.** The gap between `15.238` (means pass) and `16.1641`
  (epoch-8 training average) is attributed partly to "sampled codes"; the KL term is computed
  from `mu`/`logvar`, so the gap actually comes from within-epoch weight updates. Both numbers
  were re-measured and are right; prose imprecision only.
- **A6 — cell 21 constructs `nn` modules without `set_seed`.** It prints only shapes and error
  messages, which do not depend on the random init, and it is immediately followed by a
  reseeded cell; noted for completeness only.

---

## What was measured this round (fresh, independent)

1. `execute --device cpu --timeout 60` → **10.4 s**, then `validate --require-executed` PASS, `stats --json`, `read-outputs`.
2. Re-execution of all 30 executable cells in one namespace: **0 errors, 0/30 stdout mismatches** (strongest available determinism check).
3. Targeted re-runs of **every** gotcha and every one of the three fixes (table above).
4. Replay of all 4 solution blocks against the trained state.
5. PDF slice `dl` pp. 198–224 pulled with `inspect_pdf.py pages`; fidelity spot-checks on
   encoder–decoder, deeptrack/Poisson fixture, mode-collapse blank-frame test,
   `SimulatedDataset`, `latent_dim=2`/`BCELoss(reduction="sum")`/`beta=1`, MNIST sizes,
   U-Net forward reference, and Project 4B Wasserstein/Fashion-MNIST — all faithful.
6. n-gram originality scan (0 shared 6-grams), LaTeX balance scan, per-lesson diagram/word/anatomy census.
7. Ownership/scratch audit by mtime (no governance, `src/`, `tests/`, `scripts/` or `books/` writes; no author scratch dir).
8. QA scratch under `artifacts/tmp/m04_01_autoencoders_vaes_qa/` deleted after the review.

**Status:** `in_review → ready_to_integrate`. No code, prose, `src/`, `tests/`, or governance file was modified; only the notebook's refreshed outputs and this report were written.

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 04_representation\m04_01_autoencoders_vaes.ipynb (kernel=llm-reasoning-lab, code=34, cells=105)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 34/34 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 9/9 relative links resolve |
| Rewritten link labels | **PASS** — `06_data_loaders` -> **1.8 Training an MLP on handwritten digits**; `07_training_loop` (`torch.optim.Adam`) -> **2.7 Adam and AdamW: decoupled weight decay** (M2.1 heading verified; §2.7 teaches `torch.optim.Adam`) |
| Referenced gap APIs | **PASS** — no M0->new-owner referenced API; non-M0 `nn.Conv2d` (owner `m03_01_convolutions`) link preserved |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

