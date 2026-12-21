# QA Review — `m10_01_kv_cache_compile` (M10.1 KV Caching and torch.compile) — attempt 2

- **Task:** `m10_01_kv_cache_compile` — status `in_review`, attempts **2/2** (`author_history[-1] = author-wf24-m10_01_kv_cache_compile`)
- **Notebook:** [`10_deployment/m10_01_kv_cache_compile.ipynb`](../10_deployment/m10_01_kv_cache_compile.ipynb) (69 cells: 42 md / 27 code)
- **Promoted module / test:** [`src/from_scratch_lib/book2/kv_cache.py`](../src/from_scratch_lib/book2/kv_cache.py) / [`tests/book2/test_kv_cache.py`](../tests/book2/test_kv_cache.py)
- **QA agent:** `qa-m10-01` — fresh, independent of both authors
- **Date:** 2026-12-13 (Asia/Calcutta) · source slice: `b2` PDF pages 43–81 (printed 18–56)
- **Verdict:** **PASS — 10/10 rubric points.** The attempt-1 blocker (rubric 8, broken `FAST_DEMO = False` branch) is fixed and **verified end-to-end against the real published checkpoint** on this host: the full branch now downloads the published tokenizer, downloads the 1433.7 MB `model.safetensors`, loads it through cell 10's rename table with **no size mismatches**, builds the checkpoint's own `hidden_dim: 3072` / `rope_theta: 1_000_000.0`, and reproduces the naive token ids with cached decoding. Every quoted number, every gotcha, and all five `<details>` solution fences reproduce on a fresh execution. Advisories in §10 are non-blocking.

---

## 1. Mechanical checks

| Check | Command | Result |
| :--- | :--- | :--- |
| Claim | `uv run python scripts/task_ctl.py claim --role qa --agent qa-m10-01 --task-id m10_01_kv_cache_compile --json` | **claimed** → `review` → `in_review` |
| Execution | `uv run python scripts/nb_tool.py execute 10_deployment/m10_01_kv_cache_compile.ipynb --device cpu --timeout 60` | **EXECUTED in 12.3 s** (wall-clock **13.63 s**), exit 0, 0 tracebacks |
| Validation | `… nb_tool.py validate … --require-executed` | **PASS** — `kernel=llm-reasoning-lab, code=27, cells=69` |
| Stats | `… nb_tool.py stats … --json` | snapshot in §2 |
| Outputs | `… nb_tool.py read-outputs … --max-chars 3000` | 27/27 executed code cells carry stdout; 4 starter cells intentionally empty; 0 `error`/traceback streams; every quoted fence re-checked (§3) |
| ruff | `uv run ruff check src/from_scratch_lib/book2/kv_cache.py tests/book2/test_kv_cache.py` | **All checks passed!** (exit 0) |
| pytest | `uv run pytest tests/book2/test_kv_cache.py -q` | **12 passed** (exit 0) |
| Module-vs-inline wrap-up | cells 64–67 | `module keys == inline keys: True`, `module shares storage: True`, `module seq_len: 3`, overflow messages equal, `identical: True`, `library check 1: OK`, `library check 2: OK` |
| `FAST_DEMO = False` end-to-end | faithful replay of cells 4 + 10 + the shared generation/benchmark code with the published checkpoint (network on) | **tokenizer 11 422 654 B / vocab 151 669 / eos 151 643; checkpoint 1433.7 MB; `load_state_dict: OK`; `parameters: 751632384`; `ff width: 3072 | rope theta: 1000000.0`; `logits: (1, 10, 151936)`; naive ids == cached ids** — see §6 |

**Measured runtime:** **12.3 s** internal (`nb_tool`) / **13.63 s** wall-clock — **20.5 %** of the 60 s budget. (Attempt-1 measured 18.4 s; host variance only.)

### `stats` JSON (fresh)

```json
{
  "total_cells": 69,
  "markdown_cells": 42,
  "code_cells": 27,
  "markdown_words": 10224,
  "avg_words_nontrivial_markdown": 243.4,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 27,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "10_deployment\\m10_01_kv_cache_compile.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

---

## 2. Ten-point rubric — 10/10 PASS

| # | Check | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` PASS; `kernel=llm-reasoning-lab`; 69 well-formed cells; `execution_count` 1–27 on every code cell |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s | **PASS** | **12.3 s** internal / 13.63 s wall; exit 0; `tracebacks: 0`; `executed_code_cells: 27` |
| 3 | All 4 `required_lessons`, full depth, no stubs, no >40-line wall | **PASS** | 10.1 = cells 2–18; 10.2 = 19–39; 10.3 = 40–52; 10.4 = 53–63; wrap-up 64–68. Headings match the task strings exactly. 10 224 md words (floor 1 600), 243 words/nontrivial cell. `stub_markers: []`. Longest code cells are exactly **40 lines** (33, 66), not over the ceiling, each digested by walkthroughs 34/67 |
| 4 | `owned_gap_apis` JIT micro-lessons; `referenced_gap_apis` reminder + working link | **PASS** | 6/6 owned APIs micro-taught before production use: `tokenizers` md 3 → code 4 → md 5; preallocation md 22 → 23 → 24; `torch.bfloat16` md 25 → 26 → 27; in-place slice write md 28 → 29 → 30; `torch.compile` md 41 → 44 → 45; MPS caveats md 54 → 55 → 56. `safetensors.torch` reminder + link in cell 0 + cell 11 → [`m06_06_qwen3_model.ipynb`](../06_transformers/m06_06_qwen3_model.ipynb) (exists) |
| 5 | Accurate walkthrough after every non-starter code cell; claims match stdout; concrete reproducing gotchas | **PASS** | 22/22 non-starter code cells followed by a walkthrough. 24 quoted values re-measured fresh (§3) — all exact. 15 gotchas re-executed independently (§4) — all reproduce verbatim, including both `InductorError` texts and the overflow messages. Only advisory-level count/provenance notes remain (§10) |
| 6 | Key Takeaway + Micro-Exercise + starter + `<details>` per lesson | **PASS** | 10.1: md 16 / starter 17 / solution 18; 10.2: 37 / 38 / 39; 10.3: 50 / 51 / 52; 10.4: 61 / 62 / 63. `details_blocks: 5` (4 lessons + book exercises), `starter_code_cells: 4` |
| 7 | Fresh original prose, ASCII diagrams, balanced renderable LaTeX | **PASS** | b2 pages 43–81 read for fidelity. 10-word shingle overlap with the chapter: **1 of 8 836** notebook shingles, and it is the code identifier `torch._dynamo.config.allow_unspec_int_on_nn_module = True` — no shared sentence, analogy, exercise, or caption. ASCII diagrams in cells 2, 19, 22, 40, 53 (≥1/lesson, 5 total). No `$` LaTeX at all, so nothing unbalanced |
| 8 | `get_artifacts_dir()`, `get_device()`, `FAST_DEMO=True` + valid faithful `else:` | **PASS** | Fast path: cell 1 `FAST_DEMO = True` with the full configuration in `else:` directly below; cell 4 fixture trained under `get_artifacts_dir("fixtures/m10_01_kv_cache_compile")` (7 625 B, offline); no network call on the fast path (`hf_hub_download` only inside `if not FAST_DEMO:` at cells 4 and 10); `set_seed(123)` + `DEVICE = get_device()` + `torch: 2.15.0+cpu` / `device: cpu` printed; no `.cuda()`, no absolute paths, no `sys.path`/`os.chdir`. **Full branch now verified end-to-end against the published checkpoint (§6)** — the attempt-1 failures are gone |
| 9 | Ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, inline equality | **PASS** | `KVCache(n_layers, batch_size, num_kv_heads, max_seq_len, head_dim, dtype=torch.float32, device="cpu")`, `seq_len` property, `update(layer_idx, k, v, start_pos) -> (keys, values)`, `reset()` — exact `INTERFACES.md` §"book2/kv_cache.py" surface; buffers `(n_layers, B, H_kv, max_seq_len, D)`; in-place writes; `ValueError` on overflow. ruff clean, 12/12 pytest pass (construction, slice + prefix view, view identity, per-layer isolation, batch rows, reset reuse, zero-length update, bf16 halving/cast, overflow message, bad arguments, determinism, autograd detach). Wrap-up 65/66 asserts module ≡ inline (`torch.equal`) and drives the real `Qwen3Model` through the module cache |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11/12; `AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `pyproject.toml`, `uv.lock`, `scripts/`, `common.py`, `tests/test_common.py`, `.agents/roles/qa.md` all carry pre-task mtimes. `PROGRESS.md` (01:17:18Z) is auto-generated by `scripts/task_ctl.py render-progress`, not authored content. This QA's scratch dir removed at the end of the review (§9) |

---

## 3. Quoted-number cross-check (24 values, fresh stdout)

| # | Value quoted in prose | Prose cell | Stdout cell | Match |
| ---: | :--- | :--- | :--- | :--- |
| 1 | `tokenizer: tiny-tokenizer.json | bytes: 7625`; `vocab size: 128 | eos id: 1` | 5 | 4 | ✅ |
| 2 | `tokens: ['large', 'Ġlanguage', …]`; `ids: [94, 70, 69, 72, 56]`; round trip; unk `[0, 24, 16, 36, 43]` | 7 | 6 | ✅ |
| 3 | `prompt shape: (1, 5)`; `T = 5` | 9 | 8 | ✅ |
| 4 | `parameters: 3018240`; `ff width: 683 | rope theta: 10000.0`; `logits: (1, 5, 256)`; `1-D ids -> in_idx must have shape (B, T), got (5,)` | 11 | 10 | ✅ (`round(8·256/3) = 683`) |
| 5 | `generated ids` (16) `[58, 14, 93, …, 115]`; `decoded: 'aln atcode toltoreinprexim'`; `(1,)`; cat error | 13 | 12 | ✅ |
| 6 | `26 / 68 / 200` naive vs `9 / 13 / 21` cached; `forward calls … 16`; `200 / 68 ≈ 2.9` | 15 | 14 | ✅ (2.94) |
| 7 | Exercise: `naive positions: 126`, `cached positions: 17` | 18 | re-run | ✅ (`12·5 + 66 = 126`; `17`) |
| 8 | `keys_all: (1, 4, 16)`; `bitwise equal: False`; `max diff: 2.384185791015625e-07` | 21 | 20 | ✅ |
| 9 | `(2, 1, 2, 12, 8)`; `numel: 384`; `bytes: 1536`; toy cache `3072` bytes | 24, 32 | 23, 31 | ✅ (`384 × 4 × 2 = 3072`) |
| 10 | `fp32 itemsize: 4` / `bf16 itemsize: 2`; `bf16 matmul sum: 64.0`; mixed-dtype text | 27 | 26 | ✅ |
| 11 | `filled slice: (1, 2, 3, 8)`; `shares storage: True`; `untouched tail sum: 0.0`; clamped slice `1`; size-mismatch text | 30 | 29 | ✅ |
| 12 | `(2, 1, 1, 12, 16)`; `3072`; "`384` numbers per buffer at four bytes each, doubled" | 32 | 31 | ✅ (`384·4·2 = 3072`) |
| 13 | `cached == one pass: True` @ `2.384185791015625e-07`; `overflow -> cache overflow: positions 10..18 … max_seq_len 12`; `bf16 … 1536` | 34 | 33 | ✅ |
| 14 | real model cached step `True` @ `8.940696716308594e-07`; stale `False` @ `1.4362976551055908` | 36 | 35 | ✅ |
| 15 | `allow_unspec_int_on_nn_module: False`; `eager out: (2, 8, 32)` | 43 | 42 | ✅ |
| 16 | `OptimizedModule` / `OneBlock`; two `InductorError`s; `InvalidCxxCompiler: Compiler: cl is not found.`; `LoweringException` on max-autotune | 45 | 44 | ✅ |
| 17 | `type: OptimizedModule`; `allclose: True | max diff: 0.0` | 47 | 46 | ✅ |
| 18 | `graphs after shape (2, 8): 1` → `(2, 9): 2` → `2` | 49 | 48 | ✅ |
| 19 | Exercise: `graphs after (1, 3, 8): 1` / `(1, 4, 8): 2` | 52 | re-run | ✅ |
| 20 | `device: cpu / False / mps built: False / mps available: False`; `PyTorch is not linked with support for mps devices`; cuda handles `True` | 56 | 55 | ✅ |
| 21 | `warm-up calls: 1 | timed repeats: 3`; cached ids == naive ids | 58 | 57 | ✅ |
| 22 | `prefix 5 … 200 -> 21 (9.5x fewer)`; `prefix 200 … 3320 -> 216 (15.4x fewer)`; `same ids: True` (both) | 60, 68 | 59 | ✅ (`200/21 = 9.52`; `3320/216 = 15.37`; re-run reproduced both ratios and both `same ids: True`) |
| 23 | Exercise: `naive positions: 656`, `cached positions: 37`, `ratio: 17.7` | 63 | re-run | ✅ (`32·5 + 496 = 656`; `656/37 = 17.73`) |
| 24 | `library check 1/2` blocks; `positions 21..276 … max_seq_len 256`; `bytes: 469762048`, `MiB: 448.0` | 67, 68 | 65, 66, re-run | ✅ (`28·8·4096·128 = 117 440 512` per buffer, ×2 B ×2 = 469 762 048 = 448 MiB) |

**Exercise fences re-executed independently (5/5 exact):** `126/17` · `131072/65536` · `1/2` graphs · `656/37/17.7` · `469762048/448.0`.

---

## 4. Gotchas re-executed independently (15)

| Cell | Claim | Observed on re-run | Reproduces |
| ---: | :--- | :--- | :--- |
| 7 | Capital `E` → `<|unk|>` id `0`, silently valid ids | `unknown capital word: [0, 24, 16, 36, 43]`; `token_to_id("<|unk|>") = 0` | ✅ |
| 13 | `argmax(dim=-1)` drops the axis and `cat` refuses | `(1,)` then `Tensors must have same number of dimensions: got 2 and 1` | ✅ |
| 21 | Bit equality is the wrong cache test | `bitwise equal: False`, `max diff: 2.384185791015625e-07` | ✅ |
| 27 | `float32 @ bfloat16` raises, does not promote | `expected m1 and m2 to have the same dtype, but got: float != struct c10::BFloat16` | ✅ |
| 28/30 | A slice past the end clamps; a 1-row RHS then succeeds and writes fewer slots | `11:13` → length `1`; assigning a 1-row RHS succeeded, `slot 11` written | ✅ |
| 30 | Overrunning a cache surfaces as a shape error, not a capacity error | `The expanded size of the tensor (3) must match the existing size (4) … Target sizes: [1, 2, 3, 8].  Tensor sizes: [2, 4, 8]` | ✅ |
| 34 | Backward `start_pos` overwrites live keys, nothing raises | no exception; previously cached slot 1 replaced, slot 0 kept | ✅ |
| 36 | Stale `start_pos` silently changes the answer | `False | max diff: 1.4362976551055908` | ✅ |
| 45 | Failed inductor compile surfaces as `InductorError` | both modes raise `InductorError`; `InvalidCxxCompiler: Compiler: cl is not found.` (plain), `LoweringException: …` (max-autotune) | ✅ |
| 45 | `InductorError` is a subclass of `torch._dynamo.exc.BackendCompilerFailed` | MRO: `InductorError → BackendCompilerFailed → …` | ✅ |
| 47 | Compiled output must be `allclose` to eager | `allclose: True | max diff: 0.0` | ✅ |
| 49 | New sequence length ⇒ recompile (guards) | graphs `1 → 2 → 2` for `(2,8)`, `(2,9)`, repeat | ✅ |
| 52 | Exercise: second shape is a second graph | `1` then `2` | ✅ |
| 56 | Moving to an unavailable MPS raises, no silent fallback | `PyTorch is not linked with support for mps devices`; `cuda synchronize handle: True` | ✅ |
| 60 | `15.4x` fewer positions ≪ `15.4x` less time | re-run medians: prefix 5 `57 ms / 50 ms`; prefix 200 `191 ms / 60 ms` (≈3.2×) — consistent with the prose | ✅ |

---

## 5. Micro-lessons, depth, and anatomy

- **Lesson cycles:** 10.1 has 8 code cells over 17 cells (md 2 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12 → 13 → 14 → 15), 10.2 has 7 (20, 23, 26, 29, 31, 33, 35), 10.3 has 4 (42, 44, 46, 48), 10.4 has 3 (55, 57, 59). Every lesson has ≥2 md→code→md cycles.
- **Depth floors:** 10 224 md words (floor 1 600 for 4 lessons), avg 243 words/nontrivial markdown; 5 `<details>`; 4 starters; ≥1 `> **Watch out:**` per lesson (cells 7, 13, 21/27/30/34/36, 45/47/49, 56/60/67); zero stubs.
- **Header contract (cell 0):** Module **M10**, printed **18–56**, PDF **43–81** — all match the task JSON; source `b2` chapter 2; prerequisites (4), "What you will learn" (4), feature tables, "Previously learned features used" all present.
- **Links:** 8 of 9 relative links resolve on disk (3 × M6.6, M6.5, M7.1, 0.2, and M6.6 again from cell 11). The only unresolved link is the forward link `m10_02_batching_throughput.ipynb` in cell 68 — that notebook is still `queued` and the repo-wide convention links forward to not-yet-authored notebooks (M7.3→M7.4, M8.2→M8.3, M9.3→M9.4). Advisory only.
- **Wrap-up:** cell 68 recaps all four lessons with the exact measured values, links M10.2, and carries 3 freshly-worded book-style exercises inside one `<details>`.

---

## 6. `FAST_DEMO = False` audit — attempt-1 blockers re-verified (rubric 8)

Attempt 1 failed the task on three claims. All three were re-run here, including a real download of the published checkpoint.

### 6.1 Cell 1 / cell 10 — faithful FFN width and RoPE base (**fixed**)

Cell 1's `else:` config now carries `"hidden_dim": 3072` and `"rope_theta": 1_000_000.0`, and cell 10's `MODEL_CFG` derives both from `config` (`"hidden_dim": config["hidden_dim"]`, `"rope_theta": config["rope_theta"]`).

- Published `config.json` (`Qwen/Qwen3-0.6B`): `hidden_size 1024`, `intermediate_size 3072`, `num_hidden_layers 28`, `num_attention_heads 16`, `num_key_value_heads 8`, `head_dim 128`, `rope_theta 1000000`, `vocab_size 151936`, `max_position_embeddings 40960`, `tie_word_embeddings true` — **cell 1's else branch matches every value**, with `context_length: 4096` the only deliberate shrink, and cell 2 now says so ("its 4096-token context is a deliberate shrink from the published 40,960").
- Checkpoint header (HTTP Range, 35 552-byte header, **311 tensors**) contains every name cell 10's rename table asks for, with shapes matching the model: `self_attn.q_proj [2048,1024]`, `k_proj/v_proj [1024,1024]`, `o_proj [1024,2048]`, `q_norm/k_norm [128]`, `input_layernorm/post_attention_layernorm [1024]`, `mlp.gate_proj/up_proj [3072,1024]`, `mlp.down_proj [1024,3072]`, `embed_tokens [151936,1024]`, `lm_head [151936,1024]`, `model.norm [1024]`.
- Built at the branch's widths, the model reports `ff width: 3072 | rope theta: 1000000.0`, and `load_state_dict` of a published-shape state dict **succeeds** (no key/shape mismatch; bf16 checkpoint tensors cast into the fp32 model).
- **Regression demonstration (proves the fix is causal):** rebuild with the attempt-1 config (no `hidden_dim`, `rope_theta 10 000`) → `ff width: 2731 | rope theta: 10000.0` and `load_state_dict` raises `Error(s) in loading state_dict for Qwen3Model:` with 6 size mismatches at 2 layers (the attempt-1 report's 84 at 28 layers is the same defect).

### 6.2 Cell 4 — full-branch tokenizer exists (**fixed**)

Cell 4 now has a real `else:` branch:

```python
else:
    from huggingface_hub import hf_hub_download
    checkpoint_dir = get_artifacts_dir("checkpoints/m10_01_kv_cache_compile")
    TOKENIZER_PATH = Path(hf_hub_download("Qwen/Qwen3-0.6B", "tokenizer.json", local_dir=str(checkpoint_dir)))
tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
```

Re-run verbatim: `tokenizer: tokenizer.json | bytes: 11422654`, `vocab size: 151669 | eos id: 151643`. Cell 3's prose ("a 128-token vocabulary instead of the published tokenizer's 151,669 entries", "downloads `tokenizer.json` … into `artifacts/checkpoints/m10_01_kv_cache_compile/`", "loads that file with the same call") is now accurate, and cell 5's "the same call the full branch makes" is true.

### 6.3 Full branch end-to-end on the published weights (**new evidence**)

Faithful replay of cells 4 + 10 plus the shared generation code, with network enabled:

```text
tokenizer: tokenizer.json | bytes: 11422654
vocab size: 151669 | eos id: 151643
checkpoint downloaded: 1433.7 MB
load_state_dict: OK
parameters: 751632384
ff width: 3072 | rope theta: 1000000.0
prompt tokens: ['Ex', 'plain', 'Ġlarge', 'Ġlanguage', 'Ġmodels', 'Ġin', 'Ġa', 'Ġsingle', 'Ġsentence', '.'] ... | T = 10
logits: (1, 10, 151936) | dtype: torch.float32
naive ids: [362, 3460, 4128]
cached ids: [362, 3460, 4128]
same ids: True
decoded: ' A large language'
```

So the full path loads the real checkpoint, runs the real forward pass, and cached decoding reproduces naive decoding token-for-token on the published model. `parameters: 751632384` is the course's untied-head convention (`tie_embeddings: False`, both `tok_emb` and `out_head` loaded from the tied checkpoint weights), not a defect — see advisory §10.1. The full-scale 3 500-token × 100-token × 3-repeat benchmark is still not run (CPU budget), which cell 2 states explicitly; the benchmark code itself is shared with the fast path, which executed cleanly.

---

## 7. Ownership / hygiene audit

- Attempt-2 author window 01:09:08–01:21:41Z. In that window the only task files written are the notebook (outputs refreshed by this QA at 01:23:20Z) and nothing under `src/`/`tests/` ([`kv_cache.py`](../src/from_scratch_lib/book2/kv_cache.py) 00:41:07Z, [`test_kv_cache.py`](../tests/book2/test_kv_cache.py) 00:41:10Z — both attempt-1, both in `owned_files`, unchanged because the fix was notebook-only).
- Governance, `books/` (mtimes 2026-12-11/12), `pyproject.toml`, `uv.lock`, `scripts/`, `common.py`, `tests/test_common.py`, `.agents/roles/*`, `src/from_scratch_lib/book2/__init__.py` all carry pre-task mtimes. `PROGRESS.md` is auto-generated by `render-progress`.
- No `artifacts/checkpoints/m10_01_kv_cache_compile/` was left behind by the author (the full branch never ran during authoring). The only task artifact is the intended fast fixture `artifacts/fixtures/m10_01_kv_cache_compile/tiny-tokenizer.json` (7 625 B).
- This QA wrote only this review and refreshed notebook outputs; all scratch work lived in `artifacts/tmp/m10_01_kv_cache_compile/` and was deleted before the transition. The 1.4 GB checkpoint download lives in the standard `huggingface` user cache outside the repository.

---

## 8. Originality and source fidelity (spot-check, b2 pp. 43–81)

- Book content confirmed and correctly represented: tokenizer round-trip with `"Explain large language models."`, Qwen3-0.6B widths, `<|endoftext|>` = 151643, `generate_text_basic_stream`, 5 → 29 tokens/sec CPU, table 2.1 (M4 CPU 5, H100 51), the `allow_unspec_int_on_nn_module` flag on PyTorch ≥ 2.8, the Apple-Silicon `InductorError` / "PyTorch 2.9 or newer" note, the three-run warm-up benchmark, `mode="max-autotune"`, and the preallocation-vs-`torch.cat` tradeoff. Every one of these appears in the notebook in fresh wording and, where the notebook changes the book's approach (preallocated buffers instead of a growing cache), it says so.
- 10-word shingle overlap: **1 shared shingle** (the `torch._dynamo.config.allow_unspec_int_on_nn_module = True` identifier), 0 shared sentences.
- ASCII flow diagrams in cells 2 (naive loop / position counts), 19 (with vs without cache), 22 (five-axis cache layout), 40 (compile pipeline), 53 (benchmark method).

---

## 9. Advisories (non-blocking — do not gate integration)

1. **Cell 11 — "197 times as many".** True of the *published* tied 0.6B model (596 049 920 / 3 018 240 = 197.5), but the notebook's own full-branch model is built untied (`tie_embeddings: False`) and prints `parameters: 751632384` (≈249×). Suggest "the published 0.6B model has about 596 million parameters (with tied embeddings), roughly 197× the stand-in" so the two lines cannot look contradictory in the full branch.
2. **Cell 10 — checkpoint download path.** The tokenizer branch uses `local_dir=str(get_artifacts_dir(...))`, but the weights call `hf_hub_download("Qwen/Qwen3-0.6B", "model.safetensors")` without `local_dir`, so the 1.4 GB lands in the global HF cache rather than `get_artifacts_dir()`. Consistent with the book's downloader, but `STYLE_GUIDE.md` §9 prefers `get_artifacts_dir()` for weights; adding `local_dir=` would make the two loads symmetric.
3. **Cell 3 — "the book's chapter caches the same format as `qwen3/tokenizer-base.json`".** The book's file is ~6 MB and loaded through its own `Qwen3Tokenizer`; the full branch loads HF's 11.4 MB `tokenizer.json` (both are tokenizer JSON descriptions, both load with `Tokenizer.from_file`). Provenance wording only.
4. **Code-cell length at the ceiling.** Cells 33 and 66 are exactly 40 lines (the hard ceiling, not over it); both have a dedicated walkthrough (34, 67) that walks every step, so no undigested wall.
5. **Cell 48 — unseeded `torch.randn`.** The three calls that exercise guards use unseeded `randn` (values are irrelevant to the graph counts). Cell 59 seeds its `ids_bank` with `manual_seed(7)`, and all printed values reproduce across runs.
6. **Cell 68 forward link** to `m10_02_batching_throughput.ipynb` does not resolve yet (`m10_02` is `queued`); this matches the repo-wide forward-link convention and resolves when M10.2 lands.

---

## 10. VERDICT: PASS

10/10 rubric points. The executed fast path is unchanged and flawless (12.3 s, zero tracebacks, every quoted value and gotcha reproduces), and the single attempt-1 blocker is genuinely fixed: the `FAST_DEMO = False` branch now builds the checkpoint's own FFN width and RoPE base, loads the published 1433.7 MB Qwen3-0.6B checkpoint with no size mismatches, downloads and loads the published tokenizer through the same loader the fast path uses, and reproduces naive token ids with cached decoding on the real weights. No notebook, `src/`, `tests/`, or governance content was modified by QA; task transitions to `ready_to_integrate`.

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m10_01_kv_cache_compile` | **PASS** | Markdown cell [0] only (1 of 69) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | Non-blocking: lowercase `p0 p1 p2` in the cell-2 decoding ASCII diagram are prompt-token labels (pre-existing; not an M0/P0 module reference and `check_course.py` is clean). |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 10_deployment/m10_01_kv_cache_compile.ipynb --require-executed` → PASS.
- Rewrites (1 links): `part0_pytorch_foundations/02_tensors.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb`; label `1.0 Tensors, computation graphs, and gradients`.
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: No M0-owned `referenced_gap_apis`; `safetensors.torch` (owner `m06_06_qwen3_model`) reminder + link to `../06_transformers/m06_06_qwen3_model.ipynb` preserved.
- Preservation: All 8 pre-existing non-M0 local links preserved (including `m06_05`, `m06_06`, `m07_01`, `m10_02`).
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
