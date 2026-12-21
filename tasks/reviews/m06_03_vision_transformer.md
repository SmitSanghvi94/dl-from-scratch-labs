# QA Review — `m06_03_vision_transformer` (M6.3 Vision Transformers)

- **Reviewer:** `qa-m06-03` (fresh; `author_history[-1] = author-wf20-m06_03_vision_transformer`)
- **Task:** `m06_03_vision_transformer` · book `dl` · PDF pages 388–402 · printed 358–372
- **Notebook:** `06_transformers/m06_03_vision_transformer.ipynb`
- **Date:** 2026-12-13 (Asia/Calcutta) · **Verdict:** **PASS (10/10)**

## Measured runtime

| Run | Command | Result | nb_tool duration | Wall clock |
| :-- | :-- | :-- | ---: | ---: |
| 1 (in place) | `nb_tool.py execute … --device cpu --timeout 60` | exit 0, 0 tracebacks | **8.7 s** | 9.98 s |
| 2 (`--no-inplace`, independent) | same | exit 0 | 11.4 s | — |
| 3 (in place, determinism re-run) | same | exit 0 | **8.2 s** | 9.35 s |

Both recorded in-place runs are far inside the 60 s budget. Run 1 and run 3 produced
**byte-identical stdout** (71 printed lines compared after normalising nbconvert's
stream-chunking: `CONTENT IDENTICAL: True`), so every quoted number is deterministic
on this CPU host.

## `nb_tool.py stats` snapshot (post-execution)

```json
{
  "total_cells": 42,
  "markdown_cells": 25,
  "code_cells": 17,
  "markdown_words": 7627,
  "avg_words_nontrivial_markdown": 305.1,
  "details_blocks": 4,
  "starter_code_cells": 3,
  "executed_code_cells": 17,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "06_transformers\\m06_03_vision_transformer.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

`validate --require-executed`: `PASS … (kernel=llm-reasoning-lab, code=17, cells=42)`.

## 10-row PASS/FAIL table

| # | Check | Verdict | Evidence |
| ---: | :-- | :-- | :-- |
| 1 | nbformat v4, kernel `llm-reasoning-lab`, no JSON corruption | **PASS** | `validate --require-executed` → `PASS`; stats `kernel: llm-reasoning-lab` |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | 3 executions, exit 0 each; 8.7 s / 8.2 s; stats `tracebacks: 0`, `executed_code_cells: 17/17` |
| 3 | All 3 `required_lessons` present, full depth, no stubs, no >40-line undigested wall | **PASS** | Cell 3 `## 6.9 Images as sequences of patches`, cell 15 `## 6.10 The class token and ViT training`, cell 27 `## 6.11 Comparing CNNs and ViTs`; 7 627 md words (floor 2 000); 4/5/4 code cells per lesson; `stub_markers: []` |
| 4 | `owned_gap_apis` micro-taught before use; `referenced_gap_apis` reminder + working link | **PASS** | patch embedding: cell 8 toy + cell 9 "just-in-time micro-lesson" before cell 10; class token: cell 16 toy + cell 17 micro-lesson before cell 18; `nn.Conv2d` link in cells 0/3 → `../03_vision/m03_01_convolutions.ipynb`; `nn.TransformerEncoderLayer` link in cells 0/15 → `m06_02_transformer_block.ipynb` (all 13 relative links resolve) |
| 5 | Every non-starter code cell followed by accurate walkthrough; claims match stdout; gotchas reproduce | **PASS** | 14/14 non-starter cells followed by an md walkthrough (1→2, 4→5, 6→7, 8→9, 10→11, 16→17, 18→19, 20→21, 22→23, 28→29, 30→31, 32→33, 34→35, 36→37); every gotcha and 20+ quoted numbers re-run independently — see below |
| 6 | Every lesson: Key Takeaway + Micro-Exercise + starter cell + `<details>` solution | **PASS** | Lesson ends cells 12/13/14, 24/25/26, 38/39/40; `details_blocks: 4`, `starter_code_cells: 3` (exactly one per lesson, plus wrap-up `Book exercises` in cell 41) |
| 7 | Fresh original prose, ASCII on shape/flow changes, balanced LaTeX | **PASS** | 0 cells with unbalanced `$`; shape/flow ASCII in cells 3, 15, 27 (+11 quoted-output fences); prose/code differ in wording from `dl` pp. 388–402 (spot-checked pp. 392–397, 399, 402); page citations 363/369/372 verified against the book (≈70 % / ≈90 % CutMix / ≈98 % pretrained 2-epoch) |
| 8 | `get_artifacts_dir()`, `get_device()`, `FAST_DEMO` + faithful `else:` | **PASS** | Cell 1 `set_seed(123)`, `DEVICE = get_device()`, prints `torch:`/`device:`; cell 4 writes/loads fixture via `get_artifacts_dir("fixtures/m06_03_vision_transformer")`; `FAST_DEMO = True` + complete `else:` (CIFAR-10 `download=True`, patch 4 / depth 7 / width 384 / heads 12 / 100 epochs, mirroring book Listing 8-33); no `.cuda()`, no network in the executed path |
| 9 | Ownership; promoted module/test (none) match `INTERFACES.md`, ruff/pytest, inline agreement | **PASS** | `promoted_module: null`, `test_file: null` → no module/test/library-check required and none present; only `06_transformers/m06_03_vision_transformer.ipynb` modified for this task; no `__init__.py`/`src`/`tests`/`PROGRESS.md` edit attributable to this author |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtime 2026-12-12 13:13 (predates task activity); governance mtimes predate the author window (AGENTS/CURRICULUM/pyproject 13:21–13:22, INTERFACES 22:17 UTC, STYLE_GUIDE 18:13 UTC vs author window 22:33–22:46 UTC); `artifacts/tmp/m06_03_vision_transformer/` does **not** exist |

## Cell-indexed evidence

### Lessons and depth
- Cell 0 header: `**Module:** M6 · Transformers and modern LLM architectures`, `**Printed pages:** 358–372 · **PDF pages:** 388–402` — exactly the manifest values. Prerequisites/What-you-will-learn/new-API table/Previously-learned table all present; next-notebook link `m06_04_gpt_architecture.ipynb` resolves.
- Cell 3 (6.9): patchify intuition, 4×4 ASCII grid, `192 → 32` projection, learned-vs-sinusoidal positions.
- Cell 15 (6.10): class-token rationale, `(B,16,32) → (B,17,32)` ASCII flow, block/head wiring, offline-fixture note.
- Cell 27 (6.11): inductive bias, receptive-field ASCII, book numbers with page cites, four-step plan.
- Tail lesson is the longest (cells 27–38), not compressed.
- CST cycles: 6.9 → cells 4,6,8,10 + walkthroughs 5,7,9,11; 6.10 → 16,18,20,22 + 17,19,21,23; 6.11 → 28,30,32,34,36 + 29,31,33,35,37.
- `> **Watch out:**` callouts: cells 5, 7, 9, 11, 17, 21, 23, 29, 31, 33, 37 (≥1 per lesson).

### Gap APIs
- **patch embedding** — cell 8 (`Conv2d(3,5,4,4)` vs `unfold`+`Linear`, `allclose` → `True`), explained in cell 9, used in production at cell 10.
- **class token** — cell 16 (`.expand` storage pointer `True`, in-place `RuntimeError`, gradient `[2.0, 2.0, 2.0, 2.0]`), explained in cell 17, used in production at cell 18.
- Referenced APIs carry a one-line reminder plus a link, and are not re-taught (cell 0 rows, cell 3 `nn.Conv2d` link, cell 15 `TransformerEncoderLayer` link).

### Re-run of gotchas / quoted numbers (independent script, no notebook state)
| Claim (cell) | Quoted | Re-run result |
| :-- | :-- | :-- |
| pre-clamp pixel range (5) | `-0.456 / 1.3824`, `-0.4225 / 1.4603` | identical |
| silent channels-last view (7) | `(400,32,32,3)`; `[0.0,0.2645,0.0711]` vs `[0.0,0.1074,0.0]` | identical; `.view` succeeds, no error |
| conv == unfold+linear (9) | `True`; `(1,4,5)`; stride-2 `9` vs `4` | identical; unfold `(1,48,4)` as stated |
| wrong flatten error (11) | `addmm: mat1 and mat2 shapes cannot be multiplied (256x16 and 32x32)` | verbatim; `flatten(2)` → `(8,32,16)` |
| expand/in-place/grad (17) | storage `True`; `a view of a leaf Variable that requires grad is being used in an in-place operation.`; `[2.0, 2.0, 2.0, 2.0]` | verbatim |
| parameter counts (21) | `6176`, `8544`, `24234`; block split 3168/1056/2112/2080/64/64; 32+544+64+330 | identical; sum `6176+32+544+2·8544+64+330 = 24234` |
| missing class token (21) | `The size of tensor a (16) must match the size of tensor b (17) at non-singleton dimension 1` | verbatim |
| CNN budget (29) | `25578`; `addmm… (2048x8 and 2048x10)` | identical |
| training curve (23) | `2.3867 … 0.4308`; `0.0700` epoch 2; `0.9500` epoch 9; `False` | identical in both in-place runs |
| attention reach (33) | `17`, `(2,4,17,17)`, `0.8934`, `1024` | identical in both in-place runs |
| CutMix (37) | box `(4,26,5,27)` area `484`, `3388`, beta `0.5069`, ratio `0.5273`, losses `2.2008 / 2.3934 / 2.2918` | identical; `8·484=3872`, `7·484=3388`, gap `0.0204` |
| solution cell 14 | `tokens: 64`, `(2, 64, 32)` | identical |
| solution cell 26 | `15690`, difference `8544` | identical |
| solution cell 40 | `0.1` | identical |
| wrap-up ex. 1 / ex. 2 | `196`; box `(2,23,0,11)`, ratio `0.7744` | identical |

### Book fidelity (spot-check `dl` PDF 388–402)
- Patch embedding via a convolution whose kernel size equals its stride — book NOTE pp. 392–393 ("kernel size and stride equal to the patch size").
- Class token appended to patch embeddings; randomly-initialised **learned** position encodings — book p. 392.
- Full-scale config `patch_size=4`, `hidden_features=[384]*7`, `num_heads=12` — book Listing 8-33, matches the `else:` branch of cell 1.
- Accuracy arc 70 % → ~90 % (CutMix) → ~98 % (ImageNet-pretrained, 2 epochs) — book pp. 393, 399, 402 = printed 363/369/372, exactly the pages cited in cell 27. CutMix's "random permutation may leave images in place" caveat (book p. 397) is measured in cell 36/37 rather than asserted.
- Prose and code are freshly written (the book's numpy `CutMix` returning four values is rewritten as a torch callable; `TinyViT` is bespoke). No verbatim passage found.

## Advisory notes (non-blocking; no rubric failure)
1. Cell 5 says the pixel-range proof appears "two cells later"; it is printed in the next code cell (cell 6).
2. Cell 29 calls the parameter gap "about 6 %"; measured `1344/25578 = 5.25 %` (`1344/24234 = 5.55 %`). Loose rounding of a prose-only count, not contradicted by stdout.
3. Cells 8 and 16 use unseeded `torch.rand` for toy tensors whose reported values are structural (`allclose`, shapes, exact `2.0` gradient); determinism was nevertheless confirmed empirically across two runs.
4. Cell 19 says the class is "twenty-seven lines"; the cell source splits into 27 lines (26 code lines + trailing newline). Cosmetic count.
5. Cell 4 is 44 physical lines (38 non-blank) — at/under the 40-line ceiling counted by code, and it is fully digested by the cell-5 walkthrough (fixture builder + fast/full branches), so not an "undigested code wall".
6. Ownership note: `src/from_scratch_lib/book1/gpt.py` and `tests/book1/test_gpt.py` carry mtimes inside the author's wall-clock window, but they are the `m06_04_gpt_architecture` promoted artifacts (that notebook was being written concurrently at 04:46 local). Nothing in this task's scope (`promoted_module: null`) is involved.

## VERDICT: PASS

All 10 rubric rows pass. Runtime 8.7 s (deterministic re-run 8.2 s) on CPU, zero
tracebacks, every gotcha and every quoted number reproduces verbatim, all three
required lessons are taught in full with gap-API micro-lessons, anatomy, links,
offline fixtures, and ownership hygiene intact.

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 06_transformers\m06_03_vision_transformer.ipynb (kernel=llm-reasoning-lab, code=17, cells=42)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 17/17 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 13/13 relative links resolve |
| Rewritten link labels | **PASS** — `05_neural_networks` (`nn.Linear`) -> M1.1; the label names the API and the target §1.3 teaches it. Heading verified verbatim |
| Referenced gap APIs | **PASS** — no M0->new-owner referenced API; non-M0 owner links preserved: `nn.Conv2d` -> `m03_01_convolutions`, `nn.TransformerEncoderLayer` -> `m06_02_transformer_block` |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

