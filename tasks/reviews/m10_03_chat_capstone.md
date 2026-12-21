# QA Review — `m10_03_chat_capstone` (M10.3 Chat Interface and Capstone) — attempt 2

- **Task:** `m10_03_chat_capstone` — status `in_review`, attempts **2/2** (`author_history[-1] = author-wf28-m10_03_chat_capstone`)
- **Notebook:** [`10_deployment/m10_03_chat_capstone.ipynb`](../10_deployment/m10_03_chat_capstone.ipynb) (66 cells: 38 md / 28 code)
- **Promoted module / test:** [`src/from_scratch_lib/book2/chat.py`](../src/from_scratch_lib/book2/chat.py) / [`tests/book2/test_chat.py`](../tests/book2/test_chat.py)
- **QA agent:** `qa-wf28-m10_03_chat_capstone` — fresh, independent of `author-wf28-m10_03_chat_capstone`
- **Date:** 2026-12-14 (Asia/Calcutta) · source slice: `b2` PDF pages 422–433 (printed 397–408, appendix G)
- **Verdict:** **PASS (10/10).** The task executes cleanly on CPU in **18.5 s** (19.99 s wall), validates, replays **28/28** code cells byte-for-byte, and every prior blocking finding is genuinely fixed: the `else:` branch is now the appendix's `QWEN_CONFIG_06_B` and loads the official Qwen3-0.6B weights with **311 tensors, missing 0 / unexpected 0** (verified end-to-end), the cell-10 mask gotcha was restated and reproduces, the wrap-up decodes greedily on both sides (`0.0` printed for both), and the deployment artifact on disk now equals `APP_SOURCE` exactly. Two non-blocking defects are recorded in §9 (a literal `\n` in the test file swallowed one assertion; `MAX_TURNS` is exported but not named in `INTERFACES.md`).

---

## 1. Mechanical checks

| Check | Command | Result |
| :--- | :--- | :--- |
| Claim | `uv run python scripts/task_ctl.py claim --role qa --agent qa-wf28-m10_03_chat_capstone --task-id m10_03_chat_capstone --json` | **claimed** → `review` → `in_review` at 08:04:47Z; QA agent fresh, `author_history[-1]` differs |
| Execution | `uv run python scripts/nb_tool.py execute 10_deployment/m10_03_chat_capstone.ipynb --device cpu --timeout 60` | **EXECUTED in 18.5 s** (wall-clock **19.99 s**), exit 0, 0 tracebacks |
| Validation | `… nb_tool.py validate … --require-executed` | **PASS** — `kernel=llm-reasoning-lab, code=28, cells=66` |
| Stats | `… nb_tool.py stats … --json` | snapshot below |
| Outputs | `… nb_tool.py read-outputs …` | 28/28 executed code cells, stdout only; 3 starter cells; all 27 quoted `text` fences accounted for (§3) |
| Independent replay | all 28 code cells `exec`'d in a fresh Python process | **28/28 exact stdout matches, 0 tracebacks** |
| ruff | `uv run ruff check src/from_scratch_lib/book2/chat.py tests/book2/test_chat.py` | **All checks passed!** (exit 0) |
| pytest | `uv run pytest tests/book2/test_chat.py` | **31 passed in 4.65 s** (exit 0) |
| Module-vs-inline wrap-up | cells 60–62 | `format matches: True | characters: 171`; `temperature inline: 0.0 | library: 0.0`; `same: True` |
| Import isolation | cell 63 | `chainlit imported by the module: False` |
| `FAST_DEMO = False` end-to-end | notebook's own cells 1→19 and 34 with the flag flipped at cell 1 (network on, cached released weights) | **PASS** — 28-block config, official weights load `missing: 0 | unexpected: 0`, genuine replies; `CHECKPOINT_PATH` config sub-branch also loads (§5) |

**Measured runtime:** **18.5 s** internal (`nb_tool`) / **19.99 s** wall-clock — **30.8 %** of the 60 s budget. Author reported 22.1 s; within host variance.

### `stats` JSON (fresh, after this QA execution)

```json
{
  "total_cells": 66,
  "markdown_cells": 38,
  "code_cells": 28,
  "markdown_words": 7200,
  "avg_words_nontrivial_markdown": 189.5,
  "details_blocks": 4,
  "starter_code_cells": 3,
  "executed_code_cells": 28,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "10_deployment\\m10_03_chat_capstone.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

---

## 2. Ten-point rubric — 10/10 PASS

| # | Check | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` PASS; 66 well-formed cells; execution counts 1–28; stream splits concatenate to the quoted lines |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s | **PASS** | **18.5 s** internal / **19.99 s** wall; exit 0; `tracebacks: 0`; `executed_code_cells: 28`; stdout streams only |
| 3 | All 3 `required_lessons`, full depth, no stubs, no >40-line wall | **PASS** | 10.8 = cells 2–23 (9 code cycles); 10.9 = 24–38 (5); 10.10 = 39–59 (8); intros **416 / 286 / 255** words (floor 120); 7 200 md words, 189.5/cell, `stub_markers: []`; longest code cell **40** lines (cell 13) at the ceiling, next 38/35/32/30 — all digested by their walkthroughs |
| 4 | `owned_gap_apis` JIT micro-lessons; `referenced_gap_apis` reminder + working link | **PASS** | **chainlit**: md 25 → toy code 26 (version, hooks, decorator identity, `Message` outside a server) → walkthrough 27, *before* first production use in 30/32; **chat history**: md 44 → toy list 45 (16→12) → walkthrough 46, *before* `ChatSession` in 47. **KV cache preallocation**: reminder + [`m10_01_kv_cache_compile.ipynb`](../10_deployment/m10_01_kv_cache_compile.ipynb) in cells 18 and 50. All 5/5 relative links resolve (§6) |
| 5 | Accurate walkthrough after every non-starter code cell; claims match stdout; concrete reproducing gotchas | **PASS** | Every code cell has a walkthrough. All quoted outputs match (28/28 replay). Gotchas re-run: cell 10's `-100` claim (`loss still falls`, no exception, predicts EOT after EOT — §4), cell 8 marker shredding, cell 26/27 `ChainlitContextException`, cell 32/33 coroutine, cell 42/43 lossy decode, cell 45/46 in-place trim, cell 55/56 overflow, cell 61/62 greedy equality. The previous "empty reply" and "multi-byte fragment" claims are gone; cells 60/61 now print `temperature 0.0` on both sides |
| 6 | Key Takeaway + Micro-Exercise + starter + collapsible `<details>` per lesson | **PASS** | 10.8: KT+Try 21 / starter 22 / solution 23; 10.9: 36 / 37 / 38; 10.10: 57 / 58 / 59. `details_blocks: 4` (3 lessons + wrap-up exercises in 65); `starter_code_cells: 3`; all 3 solutions re-executed exactly (§3) |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | b2 pp. 422–433 read. **Prose-only** shared n-grams with the appendix: **0** at 8/10/12 words. The only shared n-grams are the ChatML format listing and the book's illustrative "What is 1 + 1?" / "What did I just ask?" (20 shared 10-grams, **0** outside format/example strings). ASCII diagrams: cell 2 (transport/session/model layers), cell 24 (browser → Chainlit → code), cell 39 (history → rendered ChatML); no `$` LaTeX to unbalance |
| 8 | `get_artifacts_dir()`, `get_device()`, `FAST_DEMO = True`, faithful `else:` | **PASS** | Fixtures under `get_artifacts_dir("fixtures/m10_03_chat_capstone")`; no absolute paths/`sys.path`/`os.chdir`/`.cuda()`; cell 1 prints `torch: 2.15.0+cpu` / `device: cpu`, `set_seed(123)`, model `.to(DEVICE)`; fast path takes only local fixtures (8 464 B / 242 379 B, no network). `else:` config now matches **`QWEN_CONFIG_06_B`** (b2 listing C.7, PDF p. 376: vocab 151 936 · context 40 960 · emb 1024 · 16 heads · 28 layers · hidden 3 072 · head_dim 128 · qk_norm · 8 KV heads · rope 1e6) and the official-weight path was executed end-to-end: **311 tensors, missing 0, unexpected 0** (§5) |
| 9 | Ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, inline equality | **PASS** | `format_chat_prompt(messages, system=None)`; `ChatSession(model, tokenizer, system=None, max_new_tokens=256, temperature=0.7, top_p=0.9, device="cpu")`; `send(str)->str`; `reset()->None`; `MAX_TURNS = 6`; module never imports `chainlit` (cell 63 + test). ruff clean; **31/31** pytest; wrap-up 61 reproduces format/reply equality. Owned files only (§8); `book2/__init__.py` untouched (no `chat` export). One test-assertion defect is advisory (§9.1), not a contract mismatch |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11/12; `AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `pyproject.toml`, `uv.lock`, `scripts/`, `common.py`, `tests/test_common.py`, `.agents/roles/*` all carry pre-task mtimes (2026-12-11/12). `src/from_scratch_lib/book2/__init__.py` 12:34:59 local (pre-claim) contains no `chat` export. This QA's `artifacts/tmp/m10_03_chat_capstone/` scratch deleted before transition; no `tasks/requests/` file |

---

## 3. Quoted-number cross-check (fresh stdout + independent replay)

Every fenced `text` block that mirrors program output was compared with executed stdout. **28/28 code cells replayed with 0 stdout mismatches.** The 27 `text` fences split into: 20 reproduced exactly in fast-mode stdout, 3 ASCII diagrams (cells 2/24/39), 1 shell command (cell 31), and the 3 `<details>` solutions (cells 23/38/59) plus the `else:` measurement (cell 14) reproduced in their own modes. The table lists 21 value groups (all ✅):

| # | Value quoted in prose | Prose cell | Stdout cell | Match |
| ---: | :--- | :--- | :--- | :--- |
| 1 | `dialogues: 8 | characters: 1602`; `first dialogue characters: 254` | 4 | 3 | ✅ |
| 2 | `tokenizer: chat-tokenizer.json | bytes: 8464`; `vocab size: 149 | requested: 192`; `marker ids: 2 3` | 6 | 5 | ✅ |
| 3 | `registered : [2]`; `unregistered: [45, 46, 19, 54, 48]`; `markers in dialogue 2: 5` | 8 | 7 | ✅ |
| 4 | `lengths: [56, 54, 30, 30, 32, 33, 49, 54]`; `batch: (8, 56) torch.int64 | pad id: 1`; `110 of 440` | 10 | 9 | ✅ |
| 5 | `first loss: 49.2 | final loss: 0.0`; `bytes: 242379`; `parameters: 58128`; `context length: 128` | 12 | 11 | ✅ |
| 6 | `checkpoint keys: ['config', 'state_dict'] | missing: 0 | unexpected: 0` | 14 | 13 | ✅ |
| 7 | `before: 200 | after: 104`; `keep: 104 | first kept id: 97`; `128 - 24 = 104`; `untouched when short: [7, 8, 9]`; `degenerate config: [3]` | 16 | 15 | ✅ |
| 8 | `prompt characters: 122`; `prompt tokens: 25`; `reply: 'The answer is 2.'`; question = 14 chars | 20 | 19 | ✅ |
| 9 | `chainlit: 2.12.0`; `hooks: True True`; `decorator returns the same function: True`; `ChainlitContextException` | 27 | 26 | ✅ |
| 10 | `pieces: ['The', ' answer', ' is', ' 2', '.']`; `joined: 'The answer is 2.' | same as non-streamed: True` | 29 | 28 | ✅ |
| 11 | `app: qwen3_chat_app.py | lines: 31 | bytes: 1125` (on-disk file equals `APP_SOURCE`: 1 094 chars, 31 newlines, 1 125 B) | 31 | 30 | ✅ |
| 12 | `handler: main | coroutine: True`; `calling it returns: coroutine`; `app reply: 'The answer is 2.'` | 33 | 32 | ✅ |
| 13 | `earlier question in prompt: False`; `singleturn prompt tokens: 25`; `reply: 'assistant\nadd 2.'` | 35 | 34 | ✅ |
| 14 | `characters: 219 | messages: 3` | 41 | 40 | ✅ |
| 15 | `tokens: 46 | markers: 5`; `last two ids: [67, 45]`; `last two pieces: ['assistant', '\n']`; `marker survives decode: False` | 43 | 42 | ✅ |
| 16 | `messages before: 16 | keys: ['content', 'role']`; `messages after: 12`; `2 * MAX_TURNS` | 46 | 45 | ✅ |
| 17 | `history at start: [] | keeps turns: 6`; `empty message rejected: message must be a non-empty string` | 48 | 47 | ✅ |
| 18 | `user: What is 1 + 1?` … `messages stored: 4`; `You asked what 1 + 1 is.` | 50 | 49 | ✅ |
| 19 | `prompt tokens: 25 vs 44` (19 extra); `without history: 'assistant\nadd 2.'`; `with history: 'You asked what 3 + 4 is.'` | 52 | 51 | ✅ |
| 20 | `messages: 12 | first kept: add 2 + 2`; `rendered tokens: 140 | kept: 104`; `kept prompt starts with: [' +', ' 3', '']` | 56 | 55 | ✅ |
| 21 | `format matches: True | characters: 171`; `temperature inline: 0.0 | library: 0.0`; `inline : 'The answer is 2.'`; `library: 'The answer is 2.' | same: True`; `chainlit imported by the module: False` | 62, 64 | 61, 63 | ✅ |
| — | `else:` claim: `official weights: model.safetensors | tensors: 311` / `missing: 0 | unexpected: 0` | 14 | replayed else cell 13 | ✅ exact |

## 4. Gotcha / executed-claim reproduction audit

| Cell | Claim | Re-run result | Reproduces |
| ---: | :--- | :--- | :--- |
| 10 | Skipping the `-100` mask trains the model on padding; "nothing raises … and the loss still falls" | Notebook's exact loop without masking: `first loss 32.6 → final loss 0.0`, no exception; argmax after two `<|endoftext|>` ids **is** `<|endoftext|>` (id 1), i.e. it predicts the stop id after itself | ✅ |
| 8 | A tokenizer that does not declare the marker returns `[45, 46, 19, 54, 48]` instead of `[2]` | `without_markers.encode(START)` → `[45, 46, 19, 54, 48]`; declared tokenizer → `[2]` | ✅ (now correctly attributed to `without_markers`) |
| 26/27 | `cl.Message` outside a server raises `ChainlitContextException` | `ChainlitContextException | Chainlit context not found` | ✅ |
| 32/33 | Calling an `async def` returns a coroutine without executing its body | `calling it returns: coroutine`; closed instead of awaited | ✅ |
| 42/43 | Disassembling+re-encoding the prompt is lossy (markers dropped) | 46 tokens in → marker-free string out; `marker survives decode: False` | ✅ |
| 45/46 | `keep_recent_turns` trims 16→12 in place on a user boundary | `messages after: 12 | first kept: {'role': 'user', …}` | ✅ |
| 49/52 | History changes the answer to "What did I just ask?"; 19 extra prompt tokens | `25 vs 44`; `'assistant\nadd 2.'` → `'You asked what 3 + 4 is.'` | ✅ |
| 55/56 | A 12-message history renders 140 tokens, left-truncated to 104, losing the system line | `rendered tokens: 140 | kept: 104`; starts `[' +', ' 3', '']` | ✅ |
| 60/61 | Wrap-up runs the same conversation greedily on both sides | `temperature inline: 0.0 | library: 0.0`; `same: True` | ✅ (previous 0.7-sampling defect fixed) |
| 5/13 | `FAST_DEMO=False` loads the published tokenizer and official weights | real `tokenizer.json` 11 422 654 B, vocab 151 669, markers 151 644/151 645; official `model.safetensors` 311 tensors, `missing: 0 | unexpected: 0` | ✅ |

## 5. `FAST_DEMO = False` end-to-end audit (rubric 8) — passes

The flag was flipped exactly where the setup cell says ("Flip to False for the appendix configuration"), then the notebook's own cells were executed in order (network available, released weights cached). Measured (23.2 s for cells 1→34):

```text
[cell 1]  config: {'context_length': 40960, 'max_new_tokens': 38912, 'train_steps': 0}
[cell 5]  tokenizer: tokenizer.json | bytes: 11422654
          vocab size: 151669 | requested: 151936
          marker ids: 151644 151645
[cell 11] parameters: 596049920
          context length: 40960
[cell 13] official weights: model.safetensors | tensors: 311
          missing: 0 | unexpected: 0
[cell 19] reply: '<think>\nOkay, the user is asking, "What is 1 + 1?" Let me think about how to'
```

- **Config fidelity:** the `else:` dict matches b2 listing C.7 (`QWEN_CONFIG_06_B`, PDF p. 376) on every value; `MODEL_CFG["vocab_size"]` now comes from the config (151 936), not the tokenizer (151 669), so the released embedding table fits.
- **Released weights:** `released_state` renames all 311 published tensors onto `tok_emb` / `trf_blocks.N.{norm1,norm2,att.q_norm,att.k_norm,att.*_proj,ff.*}` / `final_norm` / `out_head`; `load_state_dict` reports **missing 0, unexpected 0** — reproducing cell 14's quoted measurement exactly.
- **Custom checkpoint path:** setting `CHECKPOINT_PATH` to a config-carrying checkpoint rebuilt the module and loaded with `missing: 0 | unexpected: 0`; the bare-state-dict branch loads into the appendix configuration (listing G.2's two cases).
- **Genuine behaviour:** with official weights the notebook produces real Chainlit-style replies rather than the fixture's memorised lines.
- The fast path itself uses no network and only 08 464 B / 242 379 B fixtures; the only `hf_hub_download` calls are inside `else:` blocks (cells 5 and 13).

## 6. Micro-lessons, depth, anatomy, links

- **Lesson cycles:** 10.8 = code 3, 5, 7, 9, 11, 13, 15, 17, 19 (readings 4, 6, 8, 10, 12, 14, 16, 18, 20); 10.9 = 26, 28, 30, 32, 34 (27, 29, 31, 33, 35); 10.10 = 40, 42, 45, 47, 49, 51, 53, 55 (41, 43, 46, 48, 50, 52, 54, 56). Far above the ≥2-cycles floor.
- **Depth floors:** 7 200 md words (floor 1 200 for 3 lessons); lesson intros 416/286/255 words; **20** `> **Watch out:**` callouts (≥1/lesson, cells 8, 10, 12, 14, 16, 18, 20, 27, 29, 31, 33, 35, 41, 43, 46, 48, 50, 52, 54, 56); 3 ASCII diagrams (cells 2, 24, 39); 4 `<details>`; exactly 3 starter cells; zero stub markers; longest code cell 40 lines (ceiling), others ≤38 and digested.
- **Header (cell 0):** `# 10.3 — Chat Interface and Capstone`, Module M10, source `b2` appendix G, **Printed pages 397–408 · PDF pages 422–433** (matches the task JSON), 4 prerequisite links, 3 lesson titles verbatim, New-features table (`chainlit`, chat history), Previously-learned list.
- **Links:** 5/5 unique relative links resolve on disk: `m10_01_kv_cache_compile.ipynb`, `m10_02_batching_throughput.ipynb`, `../09_reasoning_rl/m09_04_inference_scaling.ipynb`, `../06_transformers/m06_06_qwen3_model.ipynb`, `../11_electives/m11_01_graph_neural_networks.ipynb`.
- **Wrap-up (65):** recaps all three lessons with measured values, links M11.1, carries 3 freshly-worded book exercises inside one `<details>`.

## 7. Source fidelity and originality (b2 pp. 422–433)

- Confirmed and freshly represented: the two supplementary scripts (`qwen3_chat_interface.py`, `qwen3_chat_interface_multiturn.py`), Chainlit importing the script and finding `@chainlit.on_chat_start` / `@chainlit.on_message`, `user_session` as per-connection state, `trim_input_tensor` left truncation, `stream_token` + `update()` streaming, `MAX_NEW_TOKENS = 38912`, `CHECKPOINT_PATH`, `QWEN_CONFIG_06_B`, and the single-turn-vs-multi-turn recommendation (all keywords present in the appendix extraction).
- **Originality:** prose-only comparison against pages 422–433 gives **0 shared 8-, 10-, and 12-word shingles**. The full-markdown comparison shares only ChatML format strings and the book's illustrative question pair (`What is 1 + 1?` / `What did I just ask?`); excluding format/example tokens there are **0** shared 10-word spans. No copied sentence, exercise wording, caption, or code comment.
- **Diagrams** are original (layer stack; browser→Chainlit→code flow; history→rendered prompt); none mirrors figure G.1 or C.7.

## 8. Ownership / hygiene audit

- **Author windows:** `author-wf27-…` 2026-12-14T07:06:09Z–07:22:33Z and `author-wf28-…` 07:42:32Z–08:04:20Z. Files in `owned_files` only: the notebook (last executed by QA at 13:35 local, runner-refreshed outputs), [`chat.py`](../src/from_scratch_lib/book2/chat.py) 12:39:52 local (07:09:52Z, wf27 window), [`test_chat.py`](../tests/book2/test_chat.py) 12:40:31 local (07:10:31Z, wf27 window). wf28's pass only needed notebook cells, so the module/test were correctly left unchanged.
- Governance, `books/` (mtimes 2026-12-11/12), `scripts/` (2026-12-12), `pyproject.toml`, `uv.lock`, `common.py`, `tests/test_common.py`, `.agents/roles/*` carry pre-task mtimes. `src/from_scratch_lib/book2/__init__.py` 12:34:59 local (07:04:59Z, pre-claim) contains no `chat` export — Integrator's wiring step, correctly untouched. `PROGRESS.md` 13:11:56 local (07:41:56Z) lies between the QA-fail transition (07:40:19Z) and wf28's claim (07:42:32Z), i.e. auto-render output, not an author edit.
- No `tasks/requests/` escalation file. `artifacts/tmp/m10_03_chat_capstone/` (this QA's probes) deleted before the transition; the only other `artifacts/tmp` entry is another task's `m07_06_classification_finetuning`.
- Task artifacts are the intended offline fixtures `artifacts/fixtures/m10_03_chat_capstone/` (tokenizer 8 464 B, checkpoint 242 379 B, deployed app 1 125 B = `APP_SOURCE`). `artifacts/checkpoints/m10_03_chat_capstone/tokenizer.json` (11 422 654 B) is the `else:` branch's declared download location (gitignored), not tmp clutter.
- This QA wrote only this review and refreshed notebook outputs; no notebook prose/code, `src/`, `tests/`, or governance content was modified.

## 9. Advisories (non-blocking)

1. **Dead assertion in the promoted test (should be fixed in a cleanup pass).** `tests/book2/test_chat.py:155` contains a literal `\n` inside the comment, so the intended assertion is swallowed:
   `# "c", "d", one unknown id …, then the marker id stops us.\n    assert len(model.input_widths) == 4`.
   The test still passes and still asserts `reply == "cd"` (stop before the 6-token limit), and the remaining 30 tests pass, so rubric 9 is met — but split that into a real comment plus an `assert` on its own line.
2. **`__all__` exports `MAX_TURNS`**, which `INTERFACES.md` does not name (it does document the "last 6 turns" behaviour). All specified names/arguments/defaults match exactly; the Integrator may decide whether to re-export the constant.
3. **Walkthrough values are `FAST_DEMO=True`-specific.** Flipping the flag changes printed values (cell 7 markers become 151 644/151 645, cell 15 `keep: 2048`, cell 34's reply begins with ` thinking`). Cell 2 carries the required "What changes when FAST_DEMO = False" note, but one extra sentence saying the printed ids/counts follow the fixture would avoid confusion.
4. **Wrap-up wording:** cells 60/62 say "seeded conversation"/"under a seed"; cell 61 does not reseed — determinism comes from `temperature=0.0` on both sides (printed). Wording only.
5. **`else:`-mode display:** cell 32's `app reply` demo is gated on the fast fixture checkpoint existing, so a first-ever `FAST_DEMO=False` run would skip that line while cell 33 quotes it. Cosmetic; the model-loading and generation paths themselves were verified working.

## 10. VERDICT: PASS

10/10 rubric points pass. The notebook executes offline-safe on CPU in **18.5 s**, validates, reproduces all outputs byte-for-byte (28/28), teaches all three lessons at depth with the required micro-lessons, anatomy, and exercises, and the promoted `chat.py` matches `INTERFACES.md` with a clean ruff and **31/31** passing tests. Every blocking finding from attempt 1 was fixed and independently re-verified, including the appendix configuration, the official-weight `else:` path (`311` tensors, `0/0` missing/unexpected), the reproducing `-100` mask gotcha, the greedy wrap-up, and the regenerated deployment artifact. Task is transitioned to `ready_to_integrate`.

The §9 advisories are cosmetic/test-hardening items; none gates integration.
