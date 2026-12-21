# QA Review — `m06_06_qwen3_model` (M6.6 Assembling and Running a Qwen3 Model) — attempt 1

- **Task:** `m06_06_qwen3_model` — status `in_review`, attempts 1/2 (`author_history[-1] = author-wf22-m06_06_qwen3_model`)
- **Notebook:** [`06_transformers/m06_06_qwen3_model.ipynb`](../06_transformers/m06_06_qwen3_model.ipynb) (63 cells: 41 md / 22 code)
- **Promoted module / test:** [`src/from_scratch_lib/book2/qwen3_model.py`](../src/from_scratch_lib/book2/qwen3_model.py) / [`tests/book2/test_qwen3_model.py`](../tests/book2/test_qwen3_model.py)
- **QA agent:** `qa-wf22-m06_06_qwen3_model` — independent, fresh vs the author
- **Date:** 2026-12-13 (Asia/Calcutta) · source slice: `b2` PDF pages 378–382 (printed 353–357)
- **Verdict:** **PASS — 10/10 rubric points.** Every claim about executed behaviour/output reproduces; all three exercise solutions and all nine gotchas were re-executed independently. Four non-blocking advisories are listed in §8.

---

## 1. Mechanical checks

| Check | Command | Result |
| :--- | :--- | :--- |
| Execution | `uv run python scripts/nb_tool.py execute 06_transformers/m06_06_qwen3_model.ipynb --device cpu --timeout 60` | **EXECUTED in 7.9 s** (wall-clock **9.24 s**), 0 tracebacks, exit 0 |
| Validation | `… nb_tool.py validate … --require-executed` | **PASS** — `kernel=llm-reasoning-lab, code=22, cells=63` |
| Stats | `… nb_tool.py stats … --json` | snapshot in §2 |
| Outputs | `… nb_tool.py read-outputs …` | 22/22 code cells carry `execution_count`; 0 `error` / `stderr` streams; every quoted fence checked against stdout |
| ruff | `uv run ruff check src/from_scratch_lib/book2/qwen3_model.py tests/book2/test_qwen3_model.py` | **All checks passed!** (exit 0) |
| pytest | `uv run pytest tests/book2/test_qwen3_model.py` | **27 passed** (collect-only = 27, exit 0) |
| Wrap-up module check | cells 59–61 | imports the promoted module, same-seed construction + inline `state_dict` load, compares logits, both budgets and both cached paths: `matches the library: True`, `max abs difference: 0.000e+00`, `tied counts agree: True`, `cached prefill matches: True`, `cached step matches: True` |

**Measured runtime:** 7.9 s (internal, `nb_tool`) / **9.24 s wall-clock** — 13 % of the 60 s budget.

### `stats` JSON

```json
{
  "total_cells": 63,
  "markdown_cells": 41,
  "code_cells": 22,
  "markdown_words": 7595,
  "avg_words_nontrivial_markdown": 185.2,
  "details_blocks": 3,
  "starter_code_cells": 3,
  "executed_code_cells": 22,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "06_transformers\\m06_06_qwen3_model.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

---

## 2. Ten-point rubric — 10/10 PASS

| # | Check | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate` PASS; `nbformat 4.5`; cells 0–62 well-formed, 63 cells |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s | **PASS** | **7.9 s** internal / 9.24 s wall; exit 0; 0 `error`/`stderr` outputs; every code cell has an `execution_count` |
| 3 | All `required_lessons` present, full depth, no stubs, no >40-line wall | **PASS** | 6.20 = cells 3–22 (2 567 md words, 7 code cells); 6.21 = cells 23–39 (1 825 words, 6 code cells); 6.22 = cells 40–62 (2 703 words, 8 code cells). Total md 7 595 words. No stub markers. Content code cells ≤ 29 lines (setup cell 1 = 52, template-permitted); no rushed tail lesson |
| 4 | `owned_gap_apis` JIT micro-lessons; `referenced_gap_apis` reminder + working link | **PASS** | "qwen3 model": md 4 → toy cell 5 → walkthrough 6, before first production use (cell 8 / cell 16). "tie embeddings": md 12 → toy `(8,4)` cell 13 → walkthrough 14, before cell 16. "safetensors.torch": md 41 → two-dtype toy cell 42 → walkthrough 43, before cells 44/47. `RMSNorm`, `GQA`, `SwiGLU`: one-sentence reminders + relative links in cell 3 → [`m06_05_qwen3_primitives.ipynb`](../06_transformers/m06_05_qwen3_primitives.ipynb) (exists; owns those APIs per `INTERFACES.md`). No re-teaching |
| 5 | Accurate walkthrough after every non-starter code cell; claims match stdout; concrete reproducing gotcha | **PASS** | 20/20 non-starter code cells followed by a walkthrough (1→2, 5→6, 8→9, 10→11, 13→14, 16→17, 18→19, 24→25, 27→28, 29→30, 32→33, 35→36, 42→43, 44→45, 47→48, 49→50, 52→53, 54→55, 60→61). 15+ quoted numbers re-measured (§3); 9 gotchas re-executed (§4); all 3 exercise solutions re-executed (§5) |
| 6 | Key Takeaway + Micro-Exercise + starter + `<details>` per lesson | **PASS** | 6.20: 20 / 21 / 22; 6.21: 37 / 38 / 39; 6.22: 56 / 57 / 58. `details_blocks = 3`, `starter_code_cells = 3` |
| 7 | Fresh original prose, ASCII diagrams, balanced LaTeX | **PASS** | PDF 378–382 read: no shared sentence, analogy, or comment (book covers `KVCache`/tokenizer listings; notebook writes its own safetensors + parameter-budget path). 5 flow diagrams (cells 3, 7, 23, 40, 51). `$`/`$$` balanced in every markdown cell (no odd count) |
| 8 | `get_artifacts_dir()`, `get_device()`, `FAST_DEMO=True` + valid `else:` | **PASS** | 4 `get_artifacts_dir` uses (cells 1, 42, 47, 58); `set_seed(123)`; `DEVICE = get_device()`; prints `torch: 2.15.0+cpu` / `device: cpu`. No absolute path, no `sys.path`, no `os.chdir`, no `.cuda()`. `FAST_DEMO=True` at cell 1 with a complete `else:` (published 0.6B config + HF→local rename map) — fidelity cross-checked against the real checkpoint header (§6) |
| 9 | Ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, inline equality | **PASS** | Module exports `Qwen3Block(cfg)`, `Qwen3Model(cfg)`, `forward(in_idx, position_ids=None, start_pos=0, kv_cache=None)`, `count_parameters(model, trainable_only=False)` — exact `INTERFACES.md` surface; cfg keys exact. ruff clean, 27 tests pass. Wrap-up cell 60 asserts equality (`0.000e+00`) incl. tied counts and both cache paths. Only owned files touched (§7) |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `AGENTS.md`/`STYLE_GUIDE.md`/`INTERFACES.md`/`CURRICULUM.md`/`pyproject.toml`/`uv.lock`/`common.py`/`tests/test_common.py`/`.agents/roles/qa.md` all dated 11–12 Dec (before this task); `books/` PDFs dated 11–12 Dec, unmodified; no `artifacts/tmp/m06_06_qwen3_model/` exists |

---

## 3. Quoted-number cross-check (15 values, all re-executed)

| # | Value quoted in prose | Prose cell | Stdout cell | Match |
| ---: | :--- | :--- | :--- | :--- |
| 1 | `35,008` untied / `26,816` tied (saving `8,192 = 256*32`) | 19, 20, 62 | 18, 24, 27, 32 | ✅ |
| 2 | `9,296` parameters per block | 11, 26, 28, 62 | 10, 27 | ✅ |
| 3 | `1,024 + 512 + 512 + 1,024 + 16 + 64 + 6,144` = `9,296` | 28 | 27 | ✅ (arithmetic re-summed) |
| 4 | `forgetting the four norm vectors: 9,216 \| short by: 80` | 28, 30 | 27 | ✅ |
| 5 | shares `23.40 % / 53.11 % / 0.09 %`, tables `46.80 %` | 25 | 24 | ✅ |
| 6 | `142,304` bytes = `35,008` fp32 (`140,032`) + header | 40, 48, 62 | 47 | ✅ (`35008*4 = 140 032`) |
| 7 | `25` checkpoint keys, `1 + 22 + 1 + 1` | 48, 56 | 47, 32 | ✅ |
| 8 | `11` tensors per block (4 attn + 2 QK-norm + 2 norms + 3 SwiGLU) | 48 | 10 (11 names printed) | ✅ |
| 9 | `15,730,944` per block; `2,304` / `64,512` norm vectors; `751,632,384` = `0.752B`; `596,049,920` = `596.0M`; saves `155,582,464` | 30, 62 | 29 | ✅ (all terms re-multiplied) |
| 10 | cache key shape `(1, 2, 21, 8)`; `21 = 10 + 12 - 1`; `total ids: 22` | 55, 62 | 54 | ✅ |
| 11 | `safetensors_toy.safetensors` = `168` bytes = `24` fp32 + `16` i64 + header | 43 | 42 | ✅ |
| 12 | argmax ids `174`, `212`, `81`; `next token per row: [212, 129]` | 6, 19, 50 | 5, 18, 49 | ✅ |
| 13 | `generated bytes: '\x05ì¡\x98\x19\x87ó\\\x8cM+\x99'` (latin-1 repr) | 55 | 54 | ✅ (char-for-char from stored stdout; console `read-outputs` mangles non-ASCII on cp1252 only) |
| 14 | solutions: `three blocks: 44304`, `three blocks, tied: 36112` | 22 | re-run §5 | ✅ |
| 15 | solutions: `vocab 512 untied: 51,392`, `difference: 16,384`, `file keys: 25`, `loaded counts: 26,816` | 39, 58 | re-run §5 | ✅ |

---

## 4. Gotcha re-execution (independently reproduced, not trusted from stored output)

| Cell | Claim | Re-executed result | Verdict |
| ---: | :--- | :--- | :--- |
| 10→11 | Normalizing ids raises from `norm1`, message reports tensor sizes | `RuntimeError \| The size of tensor a (3) must match the size of tensor b (32) at non-singleton dimension 1` — twice, same text | ✅ reproduces |
| 18→19 | Window guard raises `ValueError` before tensors; bad id raises raw `IndexError` from `nn.Embedding`, so a `except ValueError` misses it | `positions 0..64 exceed context_length 64`; `IndexError \| index out of range in self` | ✅ reproduces |
| 27→28 | Dropping the four norm vectors is only `80` short | `forgetting the four norm vectors: 9,216 \| short by: 80` | ✅ reproduces |
| 32→33 | `state_dict()` counts the shared table twice | `25` entries, sum `35,008` vs `parameters()` `26,816`, gap `8,192` | ✅ reproduces |
| 44→45 | `save_file` **refuses** shared storage; full message names the pair and suggests `save_model` | Full message independently captured: `Some tensors share memory …: [{'out_head.weight', 'tok_emb.weight'}]. A potential way to correctly save your model is to use \`save_model\`.` → both prose claims true | ✅ reproduces |
| 44→45 | Fixing the refusal by dropping a name breaks the strict loader | `Missing key(s) in state_dict: "out_head.weight".` | ✅ reproduces |
| 49→50 | Strict load raises; first line names the model, missing keys follow on later lines | `Error(s) in loading state_dict for Qwen3Model:` then `Missing key(s) in state_dict: "trf_blocks.2.norm1.scale", …` | ✅ reproduces |
| 54→55 | Wrong `start_pos` does not raise — it silently changes logits | `forgetting start_pos matches the full forward: False`, no exception | ✅ reproduces |
| 13→14 | Assignment ties storage; copy makes the two copies drift | `copied tensors are distinct Parameters: True`, `tied tensors are one Parameter: True`, `tied grad equals the sum of both roles: True` | ✅ reproduces |

---

## 5. Exercise solutions re-executed (extracted from cells 22 / 39 / 58, run against the notebook's own namespace)

```text
three blocks: 44304
three blocks, tied: 36112
vocab 512 untied: 51392
difference: 16384
file keys: 25
loaded counts: 26,816
```

All six expected-output values match the solution fences exactly. (Check: `35,008 + 9,296 = 44,304`; `44,304 − 8,192 = 36,112`; `35,008 + 2·(512−256)·32 = 51,392`.)

---

## 6. `FAST_DEMO = True` / faithful `else:` audit

- Fast path (executed): cell 1 fixture config, `get_artifacts_dir("fixtures/book2_qwen3")`; cell 47 writes `qwen3_tiny.safetensors` (`142,304` bytes, BF16-free fp32); no cell on the fast path imports `huggingface_hub` or touches the network (the only network call, `hf_hub_download`, sits inside the `else:` branch at cell 47).
- Full path (`else:` at cell 1 + cell 47): `model_config = dict(qwen3_06b)` and a complete HF→local rename map, `checkpoint_dir = get_artifacts_dir("checkpoints/book2_qwen3")`, then the **same** `load_file → load_state_dict → generate` path.
- Fidelity verified against the **real** published checkpoint header (`get_safetensors_metadata("Qwen/Qwen3-0.6B")`, header-only, no bulk download): **311 tensors, 28 layers, BF16**, keys `model.embed_tokens.weight`, `model.norm.weight`, `lm_head.weight`, and per layer `self_attn.{q,k,v,o}_proj.weight`, `self_attn.{q,k}_norm.weight`, `input_layernorm.weight`, `post_attention_layernorm.weight`, `mlp.{gate,up,down}_proj.weight` — every name the branch's `rename` map looks up exists, and shapes match the local modules (`q_proj [2048,1024]`, `k_proj [1024,1024]`, `o_proj [2048,1024]`, `q_norm [128]`, `gate_proj [3072,1024]`, `down_proj [1024,3072]`, `embed [151936,1024]`). `256·8 = 2048` query width, `128·8 = 1024` kv width and `hidden = 3072` match PDF p. 381 exactly.
- `FAST_DEMO = False` was **not** executed end-to-end on this host: it needs the 1.5 GB `model.safetensors` download plus a 751 M-parameter fp32 model (~3.0 GB) alongside a 1.5 GB checkpoint dict, while only **4.1 GB RAM was free** on this shared host, and it is far outside the notebook's 60 s contract. `AGENTS.md`/`STYLE_GUIDE.md` §6 explicitly allow the faithful branch to be statically valid rather than host-runnable; the header audit above is the evidence that it is complete and correct.

---

## 7. Ownership / hygiene audit

- Files touched inside the author's window (05:41–05:44 local): only [`src/from_scratch_lib/book2/qwen3_model.py`](../src/from_scratch_lib/book2/qwen3_model.py) and [`tests/book2/test_qwen3_model.py`](../tests/book2/test_qwen3_model.py) — both in `owned_files`. The notebook's later timestamp (05:53:20) is **this QA's** output refresh via `nb_tool execute`.
- `src/from_scratch_lib/book2/__init__.py` last changed 05:31:07 (the M6.5 integration), i.e. before this task's authoring window — not edited by this task.
- Governance files and `books/` carry pre-task mtimes; no new files at the repo root; artifacts all under `artifacts/` (`fixtures/book2_qwen3/`: toy, shared probe, tiny checkpoint, tiny tied checkpoint).
- No `artifacts/tmp/m06_06_qwen3_model/` directory exists. (`artifacts/tmp/` currently holds only other tasks' dirs: `m08_02_qa`, `qa_m07_03_full`.)

---

## 8. Advisories (non-blocking — no rubric point depends on them)

1. **Cell 25 — docstring attribution.** "`count_parameters` is the same helper the course uses elsewhere, and its docstring matters here" — the inline helper defined in cell 24 has no docstring; only the promoted module's helper documents the de-duplication. Suggest "the promoted helper's docstring" or drop the clause. No executed-output claim, so advisory.
2. **Cell 40 — full-path download location.** The `FAST_DEMO = False` note says the full path "downloads the published `Qwen/Qwen3-0.6B` weight file once into `artifacts/checkpoints/book2_qwen3/`". In fact `hf_hub_download` caches under the Hugging Face cache and only the *converted* file lands in the artifacts dir. Prose about an untaken branch, not stdout.
3. **Cell 1 — page citation.** The comment "Published Qwen3-0.6B widths (printed page 354)" points at printed 354 (PDF 379), which is the tokenizer listing; the `QWEN_CONFIG_06_B` widths appear at PDF 376 (printed 351) and in the model printout at PDF 381 (printed 356). Page citations are advisory per the rubric's prose scope; the widths themselves are correct and re-verified against the checkpoint header (§6).
4. **`FAST_DEMO = False` not exercised end-to-end** for the resource reasons in §6 (recorded for the Integrator's awareness, not a defect).

---

## 9. Verdict

**VERDICT: PASS** — 10/10 rubric points, 0 blocking fixes.

- Lessons 6.20 / 6.21 / 6.22 are present, deep (1 825–2 703 markdown words each), and each closes with Key Takeaway → Micro-Exercise → starter → collapsible solution.
- All three `owned_gap_apis` receive genuine toy-tensor micro-lessons before production use; all three `referenced_gap_apis` carry reminders with resolving links.
- Execution is clean in **7.9 s** (wall 9.24 s) with 0 tracebacks; the notebook is deterministic and offline on the fast path.
- `.safetensors` checkpointing, weight tying, the strict loader, and the KV-cache decode path all behave as the prose claims — including the gotchas, all of which reproduce verbatim.
- Promoted module/test match `INTERFACES.md`, pass ruff + 27 pytest tests, and cell 60 proves module-vs-inline equality at `0.000e+00`.
- Ownership, governance, `books/`, and scratch hygiene are clean.

**Transition:** `ready_to_integrate` (attempt 1, no requeue).

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 06_transformers\m06_06_qwen3_model.ipynb (kernel=llm-reasoning-lab, code=22, cells=63)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 22/22 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 13/13 relative links resolve |
| Rewritten link labels | **PASS** — `08_save_load` -> **2.4 Train, validation, and test splits** (M1.3 heading verified; §2.4 teaches `state_dict`/`torch.save`/`torch.load`) |
| Referenced gap APIs | **PASS** — no M0->new-owner referenced API; non-M0 owner links preserved: `RMSNorm`/`GQA`/`SwiGLU` -> `m06_05_qwen3_primitives` |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.
