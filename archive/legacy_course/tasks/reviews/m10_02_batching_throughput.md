# QA Review — `m10_02_batching_throughput` (M10.2 Batching and Throughput) — attempt 1

- **Task:** `m10_02_batching_throughput` — status `in_review`, attempts **1/2** (`author_history[-1] = author-m10-02`)
- **Notebook:** [`10_deployment/m10_02_batching_throughput.ipynb`](../10_deployment/m10_02_batching_throughput.ipynb) (84 cells: 55 md / 29 code)
- **Promoted module / test:** [`src/from_scratch_lib/book2/batching.py`](../src/from_scratch_lib/book2/batching.py) / [`tests/book2/test_batching.py`](../tests/book2/test_batching.py)
- **QA agent:** `qa-m10-02` — fresh, independent of `author-m10-02`
- **Date:** 2026-12-13 (Asia/Calcutta) · source slice: `b2` PDF pages 390–401 (printed 365–376, appendix E)
- **Verdict:** **PASS — 10/10 rubric points.** Every executed claim, gotcha and `<details>` output reproduces on a fresh CPU execution and in an independent in-process replay of all 29 code cells. The promoted `batching.py` matches `INTERFACES.md` exactly, passes ruff, and its 18 tests pass; the wrap-up cells assert module ≡ inline with `torch.equal`. The `FAST_DEMO = False` branch was replayed end-to-end against the published `Qwen/Qwen3-0.6B` tokenizer (11,422,654 B, network on): 500 problems, full 151,936-entry vocabulary, `(4, 8, 151936)` logits, clean decode. Advisories in §9 are non-blocking.

---

## 1. Mechanical checks

| Check | Command | Result |
| :--- | :--- | :--- |
| Claim | `uv run python scripts/task_ctl.py claim --role qa --agent qa-m10-02 --task-id m10_02_batching_throughput --json` | **claimed** → `review` → `in_review` |
| Execution | `uv run python scripts/nb_tool.py execute 10_deployment/m10_02_batching_throughput.ipynb --device cpu --timeout 60` | **EXECUTED in 7.0 s** (wall-clock **8.4 s**), exit 0, 0 tracebacks |
| Validation | `… nb_tool.py validate … --require-executed` | **PASS** — `kernel=llm-reasoning-lab, code=29, cells=84` |
| Stats | `… nb_tool.py stats … --json` | snapshot below |
| Outputs | `… nb_tool.py read-outputs …` | 29/29 code cells executed, stdout only (`stderr` streams: 0, `error` outputs: 0); 3 starter cells; every quoted fence cross-checked (§3) |
| ruff | `uv run ruff check src/from_scratch_lib/book2/batching.py tests/book2/test_batching.py` | **All checks passed!** (exit 0) |
| pytest | `uv run pytest tests/book2/test_batching.py -q` | **18 passed** (`tests/book2/test_batching.py: 18`), exit 0 |
| Module-vs-inline wrap-up | cells 79 / 81 / 82 | `ids equal : True`, `mask equal : True`, `seeded probe ids equal : True`, `seeded probe mask equal : True`, `empty batch -> sequences must contain at least one row, got []`, `library check 1: OK`; `module == inline : True`, `module batch 1 == batch 4 : True`, `first answer : ' b/a 5the'`, `library check 2: OK` |
| Independent replay | all 29 code cells `exec`'d in a fresh Python process | 50/50 quoted output lines reproduced exactly; all 4 lesson solutions + 3 wrap-up exercises reproduced exactly |

**Measured runtime:** **7.0 s** internal (`nb_tool`) / **8.4 s** wall-clock — **11.7 %** of the 60 s budget. Author reported 6.3 s; host variance only.

### `stats` JSON (fresh, after QA execution)

```json
{
  "total_cells": 84,
  "markdown_cells": 55,
  "code_cells": 29,
  "markdown_words": 11879,
  "avg_words_nontrivial_markdown": 216.0,
  "details_blocks": 4,
  "starter_code_cells": 3,
  "executed_code_cells": 29,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "10_deployment\\m10_02_batching_throughput.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

---

## 2. Ten-point rubric — 10/10 PASS

| # | Check | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` PASS; 84 well-formed cells; every code cell carries an `execution_count`; multiple stream outputs in cells 64/81 are legal nbformat stream splits (concatenation reproduces the one logical line) |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s | **PASS** | **7.0 s** internal / 8.4 s wall; exit 0; `tracebacks: 0`; `executed_code_cells: 29`; no `stderr` / `error` outputs anywhere |
| 3 | All 3 `required_lessons`, full depth, no stubs, no >40-line wall | **PASS** | 10.5 = cells 2–33 (11 code / 21 md); 10.6 = 34–58 (9 code / 16 md); 10.7 = 59–77 (6 code / 13 md); wrap-up 78–83. Headings match the task strings verbatim. 11,879 md words, 216 words/nontrivial markdown cell. `stub_markers: []`. Longest code cells: 35 lines (cell 4, both `FAST_DEMO` branches of the tokenizer fixture) and 33 (setup 1, decode loop 47) — all under the 40 ceiling, each digested by a walkthrough |
| 4 | `owned_gap_apis` JIT micro-lessons; `referenced_gap_apis` reminder + working link | **PASS** | 3/3 owned APIs micro-taught before production use: **left/right padding masks** md 12 (intuition + ASCII) → code 13 (toy rows, both paddings/masks, next-column) → walkthrough 14, then 19/20 (mask cannot be rebuilt from ids); **position offsets** md 21 (RoPE + cumsum formula + ASCII) → code 22 (toy rotary, two positions) → walkthrough 23, then 24/25 (arange vs mask-derived, `0.0` vs `1.333`); **batched generation** md 60 (six responsibilities + contracts) → code 61 (`batched_generate_inline`) → walkthrough 62, then 64/67. Referenced APIs: **KV cache preallocation** reminder in cell 48 + link to [`m10_01_kv_cache_compile.ipynb`](../10_deployment/m10_01_kv_cache_compile.ipynb) (resolves); **`.to(DEVICE)`** reminder in cell 20 + header link to [`09_gpus.ipynb`](../part0_pytorch_foundations/09_gpus.ipynb) (resolves) |
| 5 | Accurate walkthrough after every non-starter code cell; claims match stdout; concrete reproducing gotchas | **PASS** | 27 non-starter code cells all followed by a walkthrough (cells 79/81 share the reading in 82). 50 quoted output lines checked programmatically against fresh stdout: **50/50 exact**; all 4 lesson `<details>` outputs and all 3 wrap-up exercise outputs re-executed independently: exact. 16 `> **Watch out:**` callouts re-executed (§4): every behavioural claim reproduces. No executed-output contradiction found; remaining count/provenance notes are advisory (§9) |
| 6 | Key Takeaway + Micro-Exercise + starter + `<details>` per lesson | **PASS** | 10.5: KT+Try 31 / starter 32 / solution 33; 10.6: 56 / 57 / 58; 10.7: 75 / 76 / 77; `details_blocks: 4` (3 lessons + book-style exercises in 83), `starter_code_cells: 3` |
| 7 | Fresh original prose, ASCII diagrams, balanced renderable LaTeX | **PASS** | b2 pp. 390–401 read for fidelity (§8). No shared 10-gram with the appendix; one shared 8-word technical clause (advisory §9.7). ASCII diagrams in cells 2 (ragged→rectangle), 12 (left vs right padding), 21 (column vs real position), 26 (causal × padding mask), 34 (sequential vs batched), 59 (evaluation vs rollouts) — 6 total, ≥1 per lesson. LaTeX: 26 inline `$` (balanced pairs), no `$$` blocks |
| 8 | `get_artifacts_dir()`, `get_device()`, `FAST_DEMO=True` + valid faithful `else:` | **PASS** | Fast path: cell 1 `FAST_DEMO = True` with full configuration in `else:` directly below; fixture at `get_artifacts_dir("fixtures/m10_02_batching_throughput")` — `tiny-tokenizer.json` 7,131 B, **byte-identical when retrained from scratch** (§6.1), no network on the fast path (`hf_hub_download` only inside the `else:` of cell 4); `set_seed(123)` + `DEVICE = get_device()` + `torch: 2.15.0+cpu` / `device: cpu` printed; no `.cuda()`, no absolute paths, no `sys.path`/`os.chdir`, no bare `except:`. **Full branch replayed end-to-end against the published tokenizer (§6.2)** |
| 9 | Ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, inline equality | **PASS** | `left_pad_batch(sequences: list[list[int]], pad_token_id: int, device="cpu") -> tuple[Tensor, Tensor]` (ids `(B, Tmax)` int64, mask `(B, Tmax)` bool, `True` = real) and `@torch.no_grad() batched_generate(model, tokenizer, prompts, *, batch_size=4, max_new_tokens=256, temperature=0.0, top_p=1.0, device="cpu") -> list[str]` — exact `INTERFACES.md` §"book2/batching.py" surface. ruff clean, **18/18 pytest pass** (shapes/right-alignment, token order, chosen pad id, single row, `ValueError` guards incl. empty row and non-int pad id, one string per prompt, hand-checkable greedy answers, chunk-size invariance, growing bool mask, finished-row pinning, `pad_token_id` attribute preference, end-of-text fallback, neighbour independence, empty list, greedy determinism, seeded sampling, argument guards, `no_grad`). Wrap-up 79/81 drives the module against the inline functions with `torch.equal` and `==`, and adds `assert`s |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11/12; `AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `pyproject.toml`, `uv.lock`, `scripts/`, `common.py`, `tests/test_common.py`, `.agents/roles/qa.md` all carry pre-task mtimes; `src/from_scratch_lib/book2/__init__.py` 07:03:27 (pre-claim, no `batching` export — Integrator's job, untouched). `PROGRESS.md` (07:40) is auto-rendered by `scripts/task_ctl.py render-progress` and several other agents were writing concurrently (`artifacts/tmp/m07_06…`, `m09_04…`, `m09_08…`); not author content. No `tasks/requests/` file. `artifacts/tmp/m10_02_batching_throughput/` absent; only the intended fixture under `artifacts/fixtures/m10_02_batching_throughput/`. This QA's scratch removed before the transition |

---

## 3. Quoted-number cross-check (fresh stdout + independent replay)

Automated check: every fenced `text` block that mirrors program output was compared line-by-line with the executed stdout — **50/50 lines present verbatim** (the only two apparent misses were stream-output splits in cells 64/81, which concatenate to the quoted line). The independent in-process replay of all 29 code cells reproduced the same 50 values. Key values:

| # | Value quoted in prose | Prose cell | Stdout cell | Match |
| ---: | :--- | :--- | :--- | :--- |
| 1 | `tokenizer: tiny-tokenizer.json | bytes: 7131`; `vocab size: 128 | pad id: 1 | eos id: 1` | 5 | 4 | ✅ (file on disk 7,131 B; retrain byte-identical) |
| 2 | `prompts: 8 | lengths: [4, 8, 8, 8, 4, 8, 5, 11]`; `min: 4 | max: 11 | uniform: False`; `first: 'compute 2 + 2' -> [82, 48, 65, 48]`; round trip | 8 | 7 | ✅ |
| 3 | `ragged tensor -> expected sequence of length 4 at dim 1 (got 8)` | 11 | 10 | ✅ (`ValueError`, message verbatim) |
| 4 | `left next column: 2`; `right next column: [1, 2, 0]`; both toy masks | 14 | 13 | ✅ |
| 5 | `ids : (8, 11) | dtype: torch.int64 | device: cpu`; `mask: (8, 11) | dtype: torch.bool` | 17 | 16 | ✅ |
| 6 | `pads per row: [7, 3, 3, 3, 7, 3, 6, 0]`; `padded slots: 32 of 88`; `ids[mask] shape: (56,)` | 17 | 16 | ✅ (`11 − length`, sums to 32) |
| 7 | `row 0 ids/mask/text`; `mask rebuilt from ids: [[False, True], [False, True]]` | 17, 20 | 16, 19 | ✅ |
| 8 | `rotated at position 0/1`; `max |difference| : 1.432` | 23 | 22 | ✅ |
| 9 | `mask-derived real positions : [[0, 0, 1, 2]]`; `1.333`; `0.0` | 25 | 24 | ✅ (`cumsum−1`, clamp 0) |
| 10 | `plain weights, token b : [0.5849, 0.4151, 0.0]`; padded shifted row; `pad key unmasked: [0.9999, 0.0001, 0.0, 0.0]`; `max |diff| without mask : 0.5849` | 28 | 27 | ✅ |
| 11 | `padded query row weights: [nan, …]`; `nan_to_num row 0: [0.0, …]`; `mean of a row containing nan: nan` | 30 | 29 | ✅ |
| 12 | `parameters: 14080`; `causal buffer: (24, 24) | dtype: torch.bool`; `padded logits: (8, 11, 160)` | 42 | 41 | ✅ (`160·32 + 24·32 + 3·32·32 + 160·32 = 14080`) |
| 13 | `max |diff| with mask : 2.38e-07`; `no mask : 2.01e+00`; `wrong pos : 2.37e+00`; `per-row max |diff| : ['4.2e-07', …]` | 45 | 44 | ✅ (row 4 = `[39, 52, 66, 79]`, 7 pads → positions 7..10) |
| 14 | `batch at the start: (8, 11)`; `tokens per row : [6, …]`; `row 0 text ' b/a 5the'`; `row 7 text 'lifyk +riter'` | 48 | 47 | ✅ |
| 15 | Planning table `56 / 70 / 76 / 88` padded slots, waste `0.0 % / 20.0 % / 26.3 % / 36.4 %`; `warm-up runs … 1 | timed repeats: 3` | 51, 53 | 50, 52 | ✅ (`1 − 56/76 = 26.32 %`) |
| 16 | `requests per call : 1 vs 8`; `generated tokens per call : 6 vs 48` (timing digits deliberately **not** quoted) | 55 | 54 | ✅ |
| 17 | `same text at batch_size 1 and 4: True`; `answer lengths: [9, 11, 6, 8, 10, 15, 12, 12]` | 65 | 64 | ✅ (6 tokens → 6–15 characters) |
| 18 | `same seed, batch 4/1` lists; `sampled answers depend on chunking: True` | 68 | 67 | ✅ |
| 19 | `rows: 8 | padded slots: 32 of 88`; `padding share: 36.4%`; rollout `0 of 16`, `0.0%`; `trailing space changes the ids: True` | 71 | 70 | ✅ |
| 20 | rollouts list; `distinct : 4 of 4`; `text lengths: [9, 9, 11, 9]`; `seeded repeat identical: True` | 74 | 73 | ✅ |
| 21 | `empty batch -> sequences must contain at least one row, got []`; `module == inline / batch 1 == batch 4 / first answer`; both `library check` lines | 82 | 79, 81 | ✅ |
| 22 | Wrap-up recap values `32 of 88`, `0.0`/`1.333`/`0.5849`, `2.38e-07`/`2.01e+00`/`2.37e+00`, `56 → 88`, `36.4 %`, `0.0 %`, `4 of 4` | 83 | 16/24/27/44/52/70/73 | ✅ |

**`<details>` solutions re-executed independently (7/7 exact):** lesson 10.5 `[[0,0,7],[0,7,8],[7,8,9]]` / positions `[0,1,2]` · lesson 10.6 `26.3 % / 73.7 % / 0.0 %` · lesson 10.7 `chunks: 3 / padded slots: 70 / usable share: 80.0 %` · exercise 1 `7516192768 / 30064771072 / 28.0 / 448.0` · exercise 2 `5.6 / 13.0` · exercise 3 `62 / 9.7 %` (sorted pairs `(4,4)(5,8)(8,8)(8,11)`).

---

## 4. Gotchas re-executed independently (16)

| Cell | Claim | Observed on re-run | Reproduces |
| ---: | :--- | :--- | :--- |
| 11 | Ragged nesting is a `ValueError` (not `RuntimeError`); broad `except` swallows it | `ValueError: expected sequence of length 4 at dim 1 (got 8)` | ✅ |
| 14 | `token != PAD` mask is only right because no real id equals the pad id | demonstrated by cell 19: `mask [[T,T],[F,T]]` vs rebuilt `[[F,T],[F,T]]` | ✅ |
| 17 | Boolean indexing flattens; decoding it pastes every prompt together | `ids[mask]` → `(56,)`; `tokenizer.decode(flat)` = `'compute 2 + 2solve x + 3 = 11simplify 12 / 3 + 4…'` (all 8 prompts in one string) | ✅ |
| 20 | A mask rebuilt with `ids != pad_id` mislabels a real pad id | rebuilt mask loses row 0's first real token | ✅ |
| 25 | `arange(T)` is correct for one unpadded row, so a 1-row test never catches the offset bug | single-row arange == mask-derived positions `True`; padded row differs by `1.333` | ✅ |
| 28 | Unmasked padding always takes softmax mass | pad key takes `0.9999`; without the mask the row moves by `0.5849` | ✅ |
| 30 | A single `NaN` poisons every reduction over positions | `mean([1, nan, 3]) = nan`; `nan_to_num` row `[0,0,0,0]`, real rows untouched | ✅ |
| 37 | Swapping key/query broadcastings still runs (only `nan_to_num` saves pad rows) | swapped variant runs, `(8, 11, 32)`, NaN-free | ✅ |
| 45 | None of these bugs raise — forgetting the mask or using `arange` positions both return valid logits | both variants returned plausible tensors (`2.01e+00` / `2.37e+00` drift) | ✅ |
| 48 | `torch.cat` refuses a `(B,)` block next to `(B, T)` | `RuntimeError: Tensors must have same number of dimensions: got 2 and 1` | ✅ |
| 48 | Every step reallocates ids and mask with `torch.cat` | code inspection + shapes grow `(8,11) → (8,17)` across six steps | ✅ |
| 53 | Measured tokens/s counts generated tokens only while the model processes the padded rectangle | planning table `88` processed vs `56` useful at batch 8 | ✅ |
| 55 | A batch waits for its slowest row; finished rows stay in the compute batch | stub model: row 0 hits eos at step 1, loop still ran **6 forwards** (`max_new_tokens`) and pinned the finished row | ✅ |
| 65 | Decoded character lengths ≠ token counts | `[9, 11, 6, 8, 10, 15, 12, 12]` from six ids each | ✅ |
| 68 | Same seed + different chunk size ⇒ different samples (draws per step change) | `sampled answers depend on chunking: True`; both lists reproduced | ✅ |
| 71 | "Same prompt" means same ids — one trailing space changes them | `trailing space changes the ids: True` | ✅ |

---

## 5. Micro-lessons, depth, and anatomy

- **Lesson cycles:** 10.5 has 11 code cells over 32 cells (every code cell 4, 7, 10, 13, 16, 19, 22, 24, 27, 29 followed by its own walkthrough); 10.6 has 9 (36, 39, 41, 44, 47, 50, 52, 54); 10.7 has 6 (61, 64, 67, 70, 73). Every lesson has far more than the required 2 md→code→md cycles.
- **Depth floors:** 11,879 md words (floor 1,200 for 3 lessons), 216 words/nontrivial markdown cell; **16** `> **Watch out:**` callouts (≥1/lesson); 6 ASCII diagrams; 4 `<details>`; exactly 3 starter cells; zero stub markers; longest code cell 35 lines < 40 ceiling.
- **Header contract (cell 0):** `# 10.2 — Batching and Throughput`, **Module M10 · Efficient Inference and Deployment**, source `b2` appendix E, **Printed pages 365–376 · PDF pages 390–401** — all match the task JSON and the b2 TOC (appendix E printed 365–376 = PDF 390–401, appendix F starts 377/402). Prerequisites (5) with relative links, "What you will learn" (3 lessons), new-feature tables, "Previously learned features used" all present.
- **Links:** 14 of 15 relative links resolve on disk (6 unique targets: M10.1 KV cache, M6.6 Qwen3, M9.4 inference scaling, M7.1 tokenization, 0.9 GPUs, plus repeats in cells 0, 20, 48). The single unresolved link is the forward link `m10_03_chat_capstone.ipynb` in cell 83; that task is still `queued` and repo-wide forward links behave the same (3 broken forward links total: `m07_06`, `m09_06`, `m10_03`) — advisory (§9.8).
- **Wrap-up:** cell 78 md + 79 code + 80 md + 81 code + 82 reading + 83 md. Recaps all three lessons with the exact measured values, links M10.3, and carries 3 freshly-worded book-style exercises inside one `<details>`.

---

## 6. `FAST_DEMO = False` audit (rubric 8)

The notebook states explicitly (cell 2) that nothing on the full path runs here, and why: the published tokenizer download plus 500 problems × up to 512 tokens is beyond a lesson's CPU budget. The `else:` branch is nevertheless complete and correct; I verified it in three stages.

### 6.1 Fast fixture is reproducible from scratch (offline)

Deleted-nothing test: retrained the same byte-pair tokenizer from cell 4's `CORPUS` into a temp directory with the same `BpeTrainer(vocab_size=128, special_tokens=["<|unk|>", "<|endoftext|>"])` recipe:

```text
fixture retrain bytes: 7131 | committed bytes: 7131 | identical: True
retrained encodes first prompt: [82, 48, 65, 48]
```

So a cloneless-cache run trains the same 7,131-byte fixture and every quoted id (`[82, 48, 65, 48]`) survives.

### 6.2 Full branch replayed end-to-end (network on, real published tokenizer)

Verbatim replay of the `else:` branch of cells 1, 4, 7 plus the shared padding/model/decode code, with `hf_hub_download("Qwen/Qwen3-0.6B", "tokenizer.json")` (download direction redirected to a temp dir so the repo artifacts stay clean — the only deviation from the branch):

```text
FULL tokenizer: tokenizer.json | bytes: 11422654 ~MB: 11.4
FULL vocab size: 151669 | eos/pad id: 151643
FULL problems: 500 | distinct lengths: [8, 9, 10] | min/max: 8 10
FULL padded batch: (4, 8) | pads: 0 of 32
FULL params: 79036416 | logits: (4, 8, 151936) torch.float32
FULL decode rows: [2, 2, 2, 2]
FULL first prompt ids: [27706, 220, 16, 488, 220, 16, 284, 937] | answer text: [' Perryril', ' Perryril']
FULL replay seconds: 4.7
```

Evidence this supports: (a) the "about 11 MB" claim is exact (11.4 MB); (b) the full-vocabulary stand-in model builds and runs at the published 151,936 embedding width (`(4, 8, 151936)` logits); (c) `PAD_ID = EOS_ID = 151643` is inside the published vocabulary, so padding ids are legal embedding rows; (d) `decode_batch` with a real tokenizer and the real eos id decodes generated ids to text; (e) the `else:` config (`emb_dim 256`, `max_seq_len 4096`, `max_new_tokens 512`, 500 problems) is syntactically and semantically valid. The 4 × 512-token benchmark over 500 problems is still not run (CPU budget), exactly as cell 2 discloses — consistent with `STYLE_GUIDE.md` §6 ("the `else:` branch must be complete and correct, even if the host cannot run it"). Note the prompt synthesis yields only **3 distinct lengths**, an advisory (§9.5).

---

## 7. Ownership / hygiene audit

- Author window 01:54:04Z–02:12:38Z. Files in `owned_files` only: notebook 02:12:38Z-era, [`batching.py`](../src/from_scratch_lib/book2/batching.py) 07:29 (01:59Z), [`test_batching.py`](../tests/book2/test_batching.py) 07:30 (02:00Z) — all three inside the window and inside `owned_files`; notebook outputs refreshed by this QA at 07:43.
- Governance, `books/` (mtimes 2026-12-11/12), `pyproject.toml`, `uv.lock`, `scripts/`, `common.py`, `tests/test_common.py`, `.agents/roles/*` all carry pre-task mtimes. `src/from_scratch_lib/book2/__init__.py` 07:03:27 (pre-claim) contains no `batching` export — the Integrator's wiring step, correctly untouched. `PROGRESS.md` 07:40 is auto-rendered by `render-progress` while three other tasks were in flight (`artifacts/tmp/m07_06…`, `m09_04…`, `m09_08…` all 07:47–07:48), so not author content.
- No `tasks/requests/` escalation file. `artifacts/tmp/m10_02_batching_throughput/` does not exist; the only task artifact is the intended offline fixture `artifacts/fixtures/m10_02_batching_throughput/tiny-tokenizer.json` (7,131 B). No `artifacts/checkpoints/m10_02_batching_throughput/` was left behind by the author (the full branch never ran during authoring; my replay used a temp dir).
- This QA wrote only this review and refreshed notebook outputs; scratch text dump deleted before the transition.

---

## 8. Originality and source fidelity (b2 pp. 390–401)

- Book content confirmed and correctly represented: the latency/throughput split (E.1), rectangular-tensor padding obstacle and `<eos>`/`<|endoftext|>` as pad id (E.2), left padding with a pad-mask where the book's `attn_mask` uses `True = padded` (E.3, figure E.4) — the notebook's cell 12 explicitly warns that some published code uses the opposite polarity and cites the book correctly; the regular batched helper keeps finished rows pinned vs the early-stop variant (E.2, figure E.2); `evaluate_math500_batched.py --batch_size 64` and the "scale up until memory/throughput says stop" warning (E.4); self-consistency and GRPO batch repeated copies of one prompt and use the plain model (E.5/E.6); distillation needs the padding-aware model (E.7). Table E.1 numbers are quoted exactly: MATH-500 1.8 GB / 90 min → 23.39 GB / 16 min at batch 64; GRPO 68 → 19 min at batch 4; distillation 10 → 9 min. Exercise 2's `3.6×` and `1.1×` match (68/19 = 3.58; 10/9 = 1.11).
- 10-word shingle overlap with the appendix: **0** shared shingles. 8-word: **1** shared technical clause ("removes finished rows from the active compute batch", cell 55); the rest is fresh wording. Advisory §9.7.
- Diagrams are original (ragged→rectangle, left vs right padding, column-vs-position, causal × padding, sequential-vs-batched timeline, evaluation-vs-rollout batches); none mirrors a book figure.

---

## 9. Advisories (non-blocking — do not gate integration)

1. **Cell 2 ASCII diagram, row 5 mask has one too few zeros.** Row 5 (`[i j k l m n o p]`, 8 ids) is drawn as `[ P P P i j k l m n o p ]` but its mask is `[0 0 1 1 1 1 1 1 1 1 1]` (2 zeros) instead of `[0 0 0 1 1 1 1 1 1 1 1]` (3 zeros). Executed stdout says `pads per row: [7, 3, 3, 3, 7, 3, 6, 0]` — row 5 has 3 pads. Diagram/count, not executed output.
2. **"Seven lengths" appears four times** (cells 2, 8, 65, 83) for `lengths: [4, 8, 8, 8, 4, 8, 5, 11]`, which has **4** distinct lengths (4, 5, 8, 11) — "seven" looks like a slip for the 7 non-equal prompts or the 8 rows. Count-only.
3. **Cell 8: "four ids for five whitespace-separated pieces".** `compute 2 + 2` has four whitespace-separated pieces and the parenthetical lists four. Count-only.
4. **Cell 17: "the naive `row == max_len - 1` arithmetic would break"** is garbled — no such arithmetic exists in the code; suggest "the naive `max_len - len(row)` left-pad index". Cannot be executed as written, so it is not a reproducible behavioural claim.
5. **Full branch prose overstates prompt diversity.** Cells 2 and 7 say the full path "synthesises 500 different-length problems"; the replay shows 500 prompts but only 3 distinct lengths (8, 9, 10). Suggest "500 problems over a few lengths".
6. **Cell 2: "the book's batch sizes of 1, 8, 32 and 64".** Table E.1 uses 3 (self-consistency), 4 (GRPO), 32 (distillation), 64 (MATH-500 evaluation); 1 and 8 are this course's choices. Provenance wording only.
7. **Originality:** one 8-word clause is verbatim from the book (cell 55, "removes finished rows from the active compute batch") and cell 34's "a throughput optimization, not a universal speedup" closely paraphrases p. 391's thesis sentence. No shared 10-grams and no copied exercise/caption; a one-line reword in a future polish pass would make the claim exact.
8. **Forward link `m10_03_chat_capstone.ipynb`** (cell 83) does not resolve yet; that task is `queued` and the repo already ships two other unresolved forward links (`m07_06`, `m09_06`). Resolves when M10.3 lands.
9. **JIT micro-lesson shapes:** cells 13 (14 lines) and 22 (15 lines) exceed the guide's 2–8 toy-line suggestion and none of the three micro-lessons prints a `shape`/`dtype` line (the guide asks for one). Content is correct and the walkthroughs print exact values.
10. **Cell 20 device note** ("if the two disagree, the first embedding lookup raises") is not directly reproducible on this CPU-only host (no second device); standard PyTorch behaviour, no quoted output depends on it.
11. **Cell 79's outputs are read in cell 82**, after cell 81, so the two library-check code cells share one reading. Harmless, slightly off the one-walkthrough-per-cell rhythm.
12. **Timing prose is correctly hedged** ("in the authoring run", measured digits deliberately not quoted in cell 53); the observed direction reproduces (alone 1.0 ms vs 1.3 ms in a batch; throughput 1071 → 6229 prompts/s), so no stale-number risk.

---

## 10. VERDICT: PASS

10/10 rubric points. The executed fast path is clean on CPU in 7.0 s with zero tracebacks; all 50 quoted output lines, all 7 `<details>`-solution outputs, and all 16 gotchas reproduce exactly, both through `nb_tool` and through an independent in-process replay of every code cell. The three required lessons (10.5, 10.6, 10.7) are fully built with micro-lessons for all owned gap APIs and working reminders for the referenced ones. The promoted `batching.py` matches `INTERFACES.md` exactly, is ruff-clean, passes all 18 tests, and is asserted equal to the inline implementation in the wrap-up. The offline fixture is byte-reproducible, the fast path touches no network, and the `FAST_DEMO = False` branch was replayed end-to-end against the real published Qwen3-0.6B tokenizer. Governance, `books/`, `src/`, `tests/` and other tasks' files were not modified by the author; scratch is clean. The §9 items are cosmetic/prose-count advisories and do not affect executed behaviour. No notebook, `src/`, `tests/`, or governance content was modified by QA; task transitions to `ready_to_integrate`.

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m10_02_batching_throughput` | **PASS** | Markdown cells [0, 20] only (2 of 84) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | None blocking |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 10_deployment/m10_02_batching_throughput.ipynb --require-executed` → PASS.
- Rewrites (3 links): `part0_pytorch_foundations/09_gpus.ipynb` → `../01_learning/m01_02_mlp_multiclass.ipynb`; labels `1.8 Training an MLP on handwritten digits` (cells 0, 20) and `.to(DEVICE)` (cell 0).
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `.to(device)` (owner `m01_02_mlp_multiclass`) reminder + link at cells 0 and 20; `KV cache preallocation` (owner `m10_01_kv_cache_compile`) is represented by the preserved `KVCache` reminder + link at cell 0 and other `m10_01` links (cells 3, 48).
- Preservation: All 12 pre-existing non-M0 local links preserved (including `m10_01`, `m06_06`, `m09_04`, `m07_01`, `m10_03`).
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
