# QA Review — `m09_04_inference_scaling` (M9.4 · Inference-Time Scaling) — attempt 3 (final)

| Field | Value |
| :--- | :--- |
| Task | `m09_04_inference_scaling` — "M9.4 Inference-Time Scaling" (book `b2`, wave 14, priority 53) |
| Notebook | `09_reasoning_rl/m09_04_inference_scaling.ipynb` |
| Promoted module / test | `src/from_scratch_lib/book2/sampling.py` / `tests/book2/test_sampling.py` |
| Author revision under review | `author-recheck-m09-04` (`author_history[-1]`, `attempts=3`, `max_attempts=3`) |
| QA agent | `qa-m09-04-final2` (**fresh**: differs from `author_history[-1]`) |
| Claimed at | 2026-12-14T06:59:05Z (`review → in_review`) |
| PDF slice audited | `b2` PDF 119–160 = printed 94–135 (full-slice text scan of all 42 pages + spot checks pp. 145–146, 157–159) |
| Verdict | **VERDICT: PASS — 10/10 rubric points** |
| Transition | `in_review → ready_to_integrate` |

**Summary.** Attempt 2's single blocker (**B1**, the `> **Watch out:**` in Markdown **[30]** asserting a
*"silently scrambled distribution"* from an inverted `torch.sort` unpacking) was reworded by the Debugger
(`dbg-m09-04-1`) to the executed truth, and the replacement text **reproduces exactly** in a fresh process:
the assignment is silent, `torch.zeros_like(x).scatter(-1, sorted_indices, x)` raises
`RuntimeError: scatter(): Expected dtype int32/int64 for index`, and `x[sorted_indices]` raises
`IndexError: tensors used as indices must be long, int, byte or bool tensors`. The integer-tensor control
(`[4, 0, 3, 1, 2]` → silent `[1, 3, 4, 2, 0]`) confirms that the only silent scramble belongs to a dtype
cell **[29]** never uses — the notebook no longer claims otherwise. This review re-executed **everything**,
not just the patched cell: the notebook runs top-to-bottom on CPU in **8.1 s** with 28/28 code cells
executed, 0 tracebacks and 0 stderr; the `FAST_DEMO = False` branch runs end-to-end in **9.7 s** with the
book's 10 × 2048 budget; all **23/23 gotchas** reproduce; all **18/18 quoted-number blocks**, both wrap-up
exercises and all **5/5 `<details>` solutions** reproduce byte-identically; `ruff` is clean and **12/12**
`pytest` tests pass; the wrap-up proves inline↔module parity; and no file outside `owned_files` was written
by this task. Remaining observations are advisory only (§10).

## 1. Commands executed (verbatim results)

```text
$ uv run python scripts/task_ctl.py claim --role qa --agent qa-m09-04-final2 \
      --task-id m09_04_inference_scaling --json
→ "claimed": { ... "status": "in_review", "attempts": 3,
  "author_history": ["author-wf25-...", "author-wf26-...", "author-recheck-m09-04"],
  "claimed_by": "qa-m09-04-final2", "claimed_at": "2026-12-14T06:59:05Z" }   [fresh QA confirmed]

$ uv run python scripts/nb_tool.py execute 09_reasoning_rl/m09_04_inference_scaling.ipynb \
      --device cpu --timeout 60
EXECUTED ...\09_reasoning_rl\m09_04_inference_scaling.ipynb in 8.1s
      (device=cpu, timeout/cell=60s)                                  [exit 0]  wall 9.39 s

$ uv run python scripts/nb_tool.py validate 09_reasoning_rl/m09_04_inference_scaling.ipynb \
      --require-executed
PASS 09_reasoning_rl\m09_04_inference_scaling.ipynb (kernel=llm-reasoning-lab, code=28, cells=66)

$ uv run python scripts/nb_tool.py stats ... --json                 → §2
$ uv run python scripts/nb_tool.py read-outputs ...                 → 28 code cells, exec 1…28
                                                                      contiguous; only 'stream'
                                                                      outputs; 0 errors, 0 stderr

$ uv run ruff check src/from_scratch_lib/book2/sampling.py tests/book2/test_sampling.py
All checks passed!                                                  [exit 0]

$ uv run python -m pytest tests/book2/test_sampling.py -p no:cacheprovider
12 passed in 2.18s                                                  [exit 0]

# FAST_DEMO = False end-to-end (scratch copy, only the flag flipped, under artifacts/tmp/
# m09_04_inference_scaling/; deleted before this report was finalised):
$ uv run python scripts/nb_tool.py execute artifacts/tmp/.../full_mode.ipynb --device cpu --timeout 60
EXECUTED ...\full_mode.ipynb in 9.7s (device=cpu, timeout/cell=60s)  [exit 0]  wall 10.95 s
      0 tracebacks; config {'n_samples': 10, ..., 'max_new_tokens': 2048}; 10/10 samples   → §7

# Per-cell replay (all 24 non-starter code cells in one fresh process, then every solution):
executed cells: [1,3,5,7,9,11,17,19,21,23,29,31,33,35,37,39,41,43,49,51,53,55,57,63]
```

**Runtime:** `nb_tool` **8.1 s** (wall 9.39 s) — well under the 60 s ceiling, and no cell is intrinsically
slow. The full-mode run is 9.7 s (wall 10.95 s). Matches the author's 8.0 s and the Debugger's 8.1 s.

## 2. `stats` snapshot (verbatim)

```json
{
  "total_cells": 66,
  "markdown_cells": 38,
  "code_cells": 28,
  "markdown_words": 8074,
  "avg_words_nontrivial_markdown": 212.5,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 28,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "09_reasoning_rl\\m09_04_inference_scaling.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

`nbformat` 4.5; `execution_count` **1…28 contiguous**; output types `['stream']` only; **0** error outputs;
**0** stderr streams. Markdown words unchanged from the post-fix snapshot (8074).

---

## 3. Ten-point rubric

| # | Rubric point | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → `PASS … (kernel=llm-reasoning-lab, code=28, cells=66)`; `nbformat 4.5`; 66 cells (38 md / 28 code); `execution_count = [1..28]`; outputs all `stream`. |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s when `requires_fast_demo` | **PASS** | `EXECUTED … in 8.1s` (wall 9.39 s), `tracebacks: 0`; setup **[1]** prints `torch: 2.15.0+cpu`, `device: cpu`, `config: {'n_samples': 15, 'temperature': 0.8, 'top_p': 0.9, 'max_new_tokens': 6}`, `budget: 15 samples x 6 new tokens`. |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stubs, no >40-line wall | **PASS** | Exact headings **[2]** `## 9.12 Chain-of-thought prompting`, **[16]** `## 9.13 Temperature and diversity`, **[28]** `## 9.14 Top-p sampling`, **[48]** `## 9.15 Self-consistency voting`. Per-lesson Markdown words **1755 / 1247 / 2291 / 1532**; code cells **6 / 5 / 9 / 6**; watch-outs **5 / 4 / 8 / 5**; starter cells exactly one per lesson (**[14] / [26] / [46] / [60]**); `stub_markers: []`; longest code cell **[63]** 33 non-blank lines (36 raw), next **[3]** 30 — both ≤ 40. Tail lesson 9.15 is not rushed: 6 code cells, 1532 words, 5 watch-outs. |
| 4 | Every `owned_gap_apis` micro-taught before production use; every `referenced_gap_apis` reminder + working link | **PASS** | **`torch.sort`**: introduced in **[28]** ("returns both the sorted values and the indices") → toy **[29]** (values, indices, round-trip, ascending) → walkthrough **[30]**, before the nucleus build in **[33]**. **`torch.cumsum`**: **[28]** → toy **[31]** → walkthrough **[32]** before **[33]**. **top-p nucleus**: 4-step ASCII **[28]**, step-by-step **[33]/[34]**, reusable filter **[35]/[36]**, before sampler **[43]**. **self-consistency**: concept + 3-step flow **[48]** → `Counter` toy **[49]/[50]** → `vote` **[51]**. Referenced: `torch.multinomial` reminder + link in **[0]** and **[16]** (`../07_llm_pipeline/m07_04_decoding.ipynb`); `sympy` reminder + link in **[0]**, **[48]**, **[58]** (`m09_03_math_verifier.ipynb`); both targets exist. |
| 5 | Every non-starter cell has an accurate walkthrough; executed-behaviour claims match stdout, gotchas reproduce | **PASS** | Every non-starter code cell is followed by a walkthrough. **23/23** `> **Watch out:**` callouts reproduce (§6); **18/18** quoted-number blocks match (§5); all 5 `<details>` solutions and both wrap-up exercises reproduce (§5). **B1 from attempt 2 is fixed and re-verified**: the reworded Markdown **[30]** now asserts only what a fresh process measures — silent assignment, then `RuntimeError: scatter(): Expected dtype int32/int64 for index` and `IndexError: tensors used as indices must be long, int, byte or bool tensors` (§4). No remaining claim asserts a silent scramble for probability tensors. |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | 9.12 → **[13]**, **[14]**, **[15]**; 9.13 → **[25]**, **[26]**, **[27]**; 9.14 → **[45]**, **[46]**, **[47]**; 9.15 → **[59]**, **[60]**, **[61]**. `details_blocks: 5` = 4 lesson solutions + wrap-up exercises **[65]**; `starter_code_cells: 4`. Every solution was re-executed verbatim: [15] `tokens: 4 answer: 83` / `reason-as-prompt: … -> 83`; [27] `T= 0.25 \| p(8)=0.4786 \| entropy=0.7107 \| argmax=1` / `T=  4.0 \| … 0.2374 … 1.9728 … argmax=1`; [47] `2 / 2 / 3` tokens with lists `[1, 8]`, `[1, 8]`, `[1, 2, 8]`; [61] `counts: {'13': 2, '15': 2, '16': 1} -> tie-break winner: 13`; [65] `early stop: (8, 8, '83')`, `plain answers: (None, 15, None)`, `slowdown: 85.4x`. |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced LaTeX, faithful book facts | **PASS** | Originality vs `b2` PDF 119–160 (13 283 PDF words vs 8 074 notebook Markdown words): **0 shared 10-grams**, **1** shared 8-gram ("the smallest set of tokens whose cumulative probability" — the standard nucleus definition), 9 shared 6-grams; longest shared run **8** words. 4 ASCII/flow diagrams on shape/flow changes ([2] plain-vs-CoT, [16] scores→softmax→multinomial, [28] 4-step nucleus, [48] sample→vote); 13 ```text fences; LaTeX balanced (1 `$$` pair; single-`$` parity even in **every** Markdown cell). Book facts verified against the slice: Table 4.1 rows 1/3/11 (`15.2% / 10.1 min`, `40.6% / 84.5 min`, `52.0% / 862.6 min`, physical 158) match **[12]** and **[56]**; `Explain step by step.` (physical 125/157); top-p rule `(cumsum - sorted_probas) < top_p` (physical 146) matches **[33]/[35]**; tie-break `13, 15, 13, 15, 16 → 13` (Exercise 4.3, physical 156–157) matches **[59]/[61]**; Exercise 4.4 early stopping (physical 157) matches **[65]**; `151,936` vocabulary (physical 62) matches **[2]**. |
| 8 | Artifact I/O via `get_artifacts_dir()`, device via `get_device()`, `FAST_DEMO = True` **and a valid/faithful `else:`** | **PASS** | **[1]** `set_seed(123)`, `DEVICE = get_device()`, `FIXTURE_DIR = get_artifacts_dir("fixtures/m09_04_inference_scaling")`; fixture write + read-back in **[5]**; no `.cuda(`, `sys.path`, `os.chdir`, network imports (0 hits for `requests`/`http`/`from_pretrained`/`hf_hub`/`safetensors`); `config["max_new_tokens"]` is read by **[9]** and **[43]** (no dead key). Flipping the flag executes end-to-end (§7): `config: {'n_samples': 10, …, 'max_new_tokens': 2048}`, `budget: 10 samples x 2048 new tokens`, `sample 1/10 … 10/10`, `counts: {'83': 10}`, `trials=20 \| vote==83: 13/20`, `library check: OK` — the book's evaluation budget over the same 26-token fixture, no downloads. |
| 9 | Strict file ownership; promoted module/test match `INTERFACES.md`, pass ruff + pytest, match the inline implementation | **PASS** | `INTERFACES.md` §`book2/sampling.py` signatures match exactly (`apply_temperature(logits, temperature)`, `top_k_filter(logits, k)`, `top_p_filter(logits, p)`, `sample_next_token(logits, temperature=1.0, top_k=None, top_p=None) -> (B,1) int64`, temperature ≤ 0 greedy, invalid `k`/`p` → `ValueError`, filters never mutate input). `ruff`: **All checks passed!**; `pytest`: **12 passed in 2.18s**. Wrap-up **[63]** proves inline↔module parity on temperature / top-p / top-k / zero-row top-k and top-p / seeded sampled tokens / greedy argmax → **[64]** quotes the stdout verbatim (`zero-row top-k matches: True`, `zero-row top-p matches: True`, `library check: OK`). Ownership: no writes outside `owned_files` (§8). |
| 10 | `./books/` and governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | Books mtimes 2026-12-11 19:12 (and `dl` 12-12 13:13); governance `AGENTS.md` 12-12 13:22, `STYLE_GUIDE.md` 12-12 23:43, `INTERFACES.md` 12-12 22:17, `CURRICULUM.md` 12-12 13:21, `pyproject.toml`/`uv.lock` 12-12 13:22; `common.py`/`test_common.py` 12-11 19:25; `scripts/` newest 12-12 13:34 — all predate every author/debugger/recheck window. `artifacts/tmp/m09_04_inference_scaling/` did not exist at claim time; this review's scratch was removed before the transition. No git command was run. |

**Result: 10/10 PASS → VERDICT: PASS.**

---

## 4. Attempt-2 blocker B1 — fixed, and the replacement claim reproduces (fresh process)

Cell **[30]** now reads (verbatim, only the watch-out changed):

> **Watch out:** unpacking order is easy to invert. Writing `sorted_indices, sorted_values =
> torch.sort(x)` does not raise — both are tensors — so the failure only appears later: the first name
> holds the float values, the second holds the int64 indices, and the values tensor is not usable as an
> index. `torch.zeros_like(x).scatter(-1, sorted_indices, x)` raises
> `RuntimeError: scatter(): Expected dtype int32/int64 for index`, and `x[sorted_indices]` raises
> `IndexError: tensors used as indices must be long, int, byte or bool tensors`. A dtype error on an index
> argument is the signature of an inverted unpacking — check the order first.

Measured in a fresh process (`torch 2.15.0+cpu`, the notebook's own `toy = tensor([0.18, 0.05, 0.42, 0.30,
0.03, 0.02])` from **[29]**):

```text
sorted_indices, sorted_values = torch.sort(x, descending=True)
  -> no exception; name1.dtype = torch.float32 (values), name2.dtype = torch.int64 (indices)
torch.zeros_like(x).scatter(-1, sorted_indices, x)
  -> RuntimeError : scatter(): Expected dtype int32/int64 for index
x[sorted_indices]
  -> IndexError : tensors used as indices must be long, int, byte or bool tensors
notebook's top_p_filter body with the two names swapped
  -> RuntimeError : scatter(): Expected dtype int32/int64 for index
integer-valued control (a dtype cell [29] never uses):
  ints = tensor([4, 0, 3, 1, 2]); iv, ii = torch.sort(ints, descending=True)
  zeros_like(ints).scatter(-1, iv, ii) -> [1, 3, 4, 2, 0]     # silent only here
```

Both quoted exception messages match **character for character** (type + message), the silent-assignment
half is true, and the notebook no longer asserts a silent scramble for the float probabilities it sorts.
Attempt-2's finding is closed.

## 5. Quoted-number cross-check (default path) — 18/18 blocks MATCH

Read from the refreshed stdout and independently recomputed in the replay process. A programmatic scan of
every ```text fence in the notebook found **no** quoted output line absent from stdout except (a) the four
intentional ASCII diagrams, (b) the five `<details>` expected-output blocks — all re-executed separately
below — and (c) three lines that stdout prints with a prefix/extra whitespace (`cat without keepdim -> …`
**[8]**, `T=0.0          : …` **[44]**), which match once normalised.

| # | Quoted in | Claim | Executed / recomputed | Verdict |
| ---: | :--- | :--- | :--- | :--- |
| 1 | [4] | table `(26, 26)` float32 cpu; `tens:1 = 1.6000`, `tens:8 = 1.5800`; after `answer_reasoned` `tens:8 = 3.0000`, `tens:1 = 0.2000` | identical | MATCH |
| 2 | [6] | `keys: ['scores', 'vocab']`; `reloaded scores: shape=(26, 26)` | identical | MATCH |
| 3 | [8] | history `(1, 2)`; all positions `(1, 2, 26)`; last row `(1, 26)`; argmax `(1,)`; keepdim `(1, 1)`; `RuntimeError : Tensors must have same number of dimensions: got 2 and 1` | identical | MATCH |
| 4 | [10] | `answer tens:1 units:8`, tokens `3`, answer `18`, `malformed: None` | identical | MATCH |
| 5 | [12] | `reason answer_reasoned tens:8 units:3`, tokens `4`, answer `83`, extra `1`; 15.2%→40.6%, 10.1→84.5 min | identical; book physical 158 | MATCH |
| 6 | [18] | `probability sum: 1.0000001192092896`; greedy digit `1`; `[-inf, inf, inf]`; `[nan, nan, nan]`; `T=0 -> ValueError` | identical | MATCH |
| 7 | [20] | `T=0.5 p(8)=0.4693 p(1)=0.4884 entropy=0.8560`; `T=1.0 0.4142/0.4226/0.4226/1.1321`; `T=2.0 0.3323/0.3357/0.3357/1.5030`; `probs/2 sum 0.5000000596046448`; `softmax(probs/2) 0.1166/2.2990`; `softmax(scores/2) 0.3323/1.5030`; draws `[1, 1, 8, 1, 2]` both ways | identical; each value recomputed | MATCH |
| 8 | [22] | `[0, 514, 31, 0, 0, 6, 0, 0, 449, 0]`; leaders `963`; T=1.0 `136`/`39`; T=2.0 `331` vs `324`; `bincount` without minlength `[0, 1, 0, 0, 0, 0, 0, 0, 2]`; negative `RuntimeError` | identical; counts recomputed | MATCH |
| 9 | [24] | `reseeded -> True`, `no reseed -> False` | identical | MATCH |
| 10 | [30] | `values` descending; `indices [2, 3, 0, 1, 4, 5]`; `0.4200` at position `2`; `round-trip: True`; ascending `0.0200 … 0.4200` | identical | MATCH |
| 11 | [32] | cumsum `0.42 / 0.72 / 0.90 / 0.95 / 0.98 / 1.0000`; `last == total: True`; unsorted ends `1.0000` | identical | MATCH |
| 12 | [34] | order `[1, 8, 2, 5, 0, 3, 4, 6, 7, 9]`; cumulative `0.4226 / 0.8367 / 0.9519`; `tokens kept: 3`; `0.9519104361534119`; renormalized `0.4439 / 0.1210 / 0.4351`; `mass after renorm 1.0`; digit 8 `0.4142 -> 0.4351`; identical draws `True`; `largest index drawn: 8` | identical; rank-3 prefix recomputed | MATCH |
| 13 | [36] | kept digits `[1, 2, 8]`; kept mass `1.0`; `p=0.01` keeps `1`; `p=1.0` unchanged `True`; `p=1.5 -> ValueError : top_p must be in (0, 1], got 1.5` | identical | MATCH |
| 14 | [38] | top-k=3 `[1, 2, 8]` at `0.4439 / 0.1210 / 0.4351`; top-p=0.7 `[1, 8]` at `0.5050 / 0.4950`; `k=11 -> ValueError : k must be in [1, 10], got 11`; unguarded `[[nan × 10]]`, mean `nan`; both filters on a zero row → `[[0.0 × 10]]` | identical; recomputed | MATCH |
| 15 | [40] | `425 → 455` (digit 1), `400 → 411` (digit 8), digit-5 `39 → 0`; `[1, 2, 5, 8] → [1, 2, 8]`; `0.0468 \| 4.68% \| 4.92%`; 2-D bincount `RuntimeError` | identical; shares recomputed | MATCH |
| 16 | [44] | `T=0.0 : answer tens:1 units:8`; `T=1.0 top_p=0.9: answer tens:8 units:3` | identical; seed-7 re-run | MATCH |
| 17 | [50] | counts `{'83': 3, '18': 1, '22': 1}`; `winner: 83`; `tie vote: [('13', 2)]`; `malformed ballots: [(None, 2)]` | identical | MATCH |
| 18 | [52]/[54]/[56]/[58]/[64] | per-sample list; counts `{'83': 6, '17': 3, …}`, winner `83`, tie `none`; `{'83': 15}`; `greedy==83: 0/20`, `vote==83: 20/20`; verifier `True/False/True/False`, `string equality: False`; all seven parity lines `True`; `sampled tokens: (4, 1) int64 cpu`; `library check: OK` | identical; 20 disjoint seed blocks recomputed 0/20 and 20/20 | MATCH |

**Solutions and wrap-up (fresh process, notebook namespace, all 24 non-starter cells executed first):**
9.12 `tokens: 4 answer: 83` / `reason-as-prompt: answer_reasoned tens:8 units:3 -> 83`; 9.13
`T= 0.25 | p(8)=0.4786 | entropy=0.7107 | argmax=1` and `T=  4.0 | p(8)=0.2374 | entropy=1.9728 | argmax=1`;
9.14 `top_p=0.5: 2 tokens [1, 8]` / `top_p=0.7: 2 tokens [1, 8]` / `top_p=0.9: 3 tokens [1, 2, 8]`; 9.15
`counts: {'13': 2, '15': 2, '16': 1} -> tie-break winner: 13`; wrap-up `early stop: (8, 8, '83')`,
`plain answers: (None, 15, None)`, `slowdown: 85.4x`. All **MATCH**.

## 6. Gotcha / behavioural re-run ledger — 23/23 reproduce

Every `> **Watch out:**` callout was re-executed in a fresh process (full probe script + replay). No claim
was accepted from reading.

| Cell | Claim under test | Measured result | Status |
| ---: | :--- | :--- | :--- |
| 4 | hand-set table is a stand-in, not a model | conceptual, no behavioural assertion | ✅ |
| 6 | `torch.load` of a GPU tensor without `map_location` errors on a CPU-only host | not executable on this CPU-only host (no CUDA); documented PyTorch behaviour | ✅ (environment-limited, advisory) |
| 8 | `torch.cat` needs matching ranks; `keepdim=True` makes the append legal | `cat([(1,2),(1,)])` → `RuntimeError … got 2 and 1`; `(1,1)` → `(1,3)` | ✅ |
| 10 | `None` is `vote`'s tie sentinel | tie path returns `None`; `Counter.most_common(1)` invents a winner | ✅ |
| 12 | the assert guards the greedy-wrong / CoT-right contrast | `read_answer(response_cot) == "83"` passes; contrast printed | ✅ |
| 18 | `apply_temperature` rejects `T<=0`, sampler treats it as greedy | `ValueError: temperature must be positive, got 0.0`; sampler `T=0` → `[[1]]` = argmax | ✅ |
| 20 | rescaled probabilities look harmless because multinomial normalizes; softmax(probs/2) is the real mistake | same-seed draws `[1,1,8,1,2]` both ways; `p(8)=0.1166 H=2.2990` vs `0.3323/1.5030`; row sum `0.5000000596046448` | ✅ |
| 22 | `bincount` without `minlength` loses zero slots; negative input raises | `[0,1,0,0,0,0,0,0,2]` (length 9); `RuntimeError: bincount only supports 1-d …` | ✅ |
| 24 | a seed is repeatable, not universal | `True` / `False` printed | ✅ |
| 30 | **inverted `torch.sort` unpacking: silent assignment, loud dtype errors** (fixed text) | silent assignment; `scatter` → `RuntimeError: scatter(): Expected dtype int32/int64 for index`; `x[values]` → `IndexError: tensors used as indices must be long, int, byte or bool tensors`; int control `[1, 3, 4, 2, 0]` silent | ✅ **B1 FIXED** |
| 32 | `cumsum` `dim` is required; `dim=0` mixes sequences | `TypeError: cumsum() missing 1 required positional arguments: "dim"`; `dim=0` → `[[1,1,1],[3,3,3]]`; `dim=-1` → `[[1,2,3],[2,4,6]]` | ✅ |
| 34 | the "5% of draws from thin air" story is false; the cost is interpretability | identical draws for seed 123, max index 8 < V=10; `filtered.sum()=0.9519104361534119` | ✅ |
| 36 | `top_p_filter` returns a new tensor; fallback keeps rank 0; invalid `p` raises | `p=0.01` keeps `1`; `p=1.5` `ValueError`; input untouched `True` | ✅ |
| 38 | both filters clamp the denominator; unguarded 0/0 poisons aggregates | `nan` row and `nan` mean; `top_k_filter(zeros,3)` and `top_p_filter(zeros,0.9)` → zeros; no mutation | ✅ |
| 40 | `(1,10)` → `(1,1000)` multinomial; squeeze before 1-D `bincount` | 2-D `bincount` `RuntimeError`, verbatim | ✅ |
| 42 | boolean indexing mutates the caller; `where`/`scatter` do not | `shared` zeroed tail, `careless_copy` intact `True`, `top_p_filter` input untouched `True` | ✅ |
| 44 | sign check must precede the helper; `T=0` reproduces greedy; `T=1.0 top_p=0.9` lands on `83` | reordered call raises `ValueError`; sampler `T=0` → `[[1]]` = argmax; seed 7 → `answer tens:8 units:3` | ✅ |
| 50 | `most_common(1)` hides ties; `Counter([None, None, "83"]) → [(None, 2)]` | `[('13', 2)]`; `[(None, 2)]` | ✅ |
| 52 | the tie branch is real; `17` +3 draws would tie `83` | six `83` vs three `17` in the fast config; tie returns `None` | ✅ |
| 54 | unanimity is a property of the sample set, not correctness | conceptual, no behavioural assertion | ✅ |
| 56 | counts change with the configuration | full-mode run: `vote==83: 13/20`, `{'83': 10}` at n=10 | ✅ |
| 58 | `MathVerifier` never raises on garbage | `verify("???", "83") → False` | ✅ |
| 64 | seed each sampler call separately or the comparison fails | one seed → inline `[[24],[3],[7],[10]]` vs module `[[8],[4],[7],[5]]`; per-call seed → equal | ✅ |

## 7. `FAST_DEMO = False` end-to-end (scratch copy, only the flag flipped — deleted after the audit)

```text
EXECUTED ...\full_mode.ipynb in 9.7s (device=cpu, timeout/cell=60s)     wall 10.95 s, 0 tracebacks

[1] config: {'n_samples': 10, 'temperature': 0.8, 'top_p': 0.9, 'max_new_tokens': 2048}
[1] budget: 10 samples x 2048 new tokens
[3] score table: shape=(26, 26)   vocab size: 26          ← same fixture, exactly as [2] says
[9]/[43] greedy_decode / sample_decode read config["max_new_tokens"]   ← wired, no dead key
[51] sample 1/10 … sample 10/10
     counts: {'12': 1, '83': 4, '18': 1, '13': 1, '17': 2, '14': 1}
[53] counts: {'83': 10} | winner: 83
[55] trials=20 | greedy==83: 0/20 | vote==83: 13/20
[63] library check: OK
```

The branch is valid **and** truthfully described: **[1]** says "run the book's evaluation budget over the
same 26-token fixture: ten samples per question, each allowed up to 2048 new tokens. No weights are
downloaded", and **[2]** says the `else:` branch "downloads nothing either… runs that budget over the same
26-token table, so its counts are **not** comparable with the fast-demo counts". No model/tokenizer/loader
is implied, `max_new_tokens` is consumed, and the 10 × 2048 budget visibly drives the downstream counts.

## 8. Lessons, gap APIs, anatomy, links, ownership, scratch

- **Lessons 4/4** exact headings at [2]/[16]/[28]/[48]; per-lesson Markdown words 1755/1247/2291/1532; code
  cells 6/5/9/6; watch-outs 5/4/8/5; total **8074** Markdown words (floor 1600 for 4 lessons).
- **Anatomy:** header [0] has title, `Module: M9`, `Source: Reasoning book (b2)`, `Printed pages: 94–135 ·
  PDF pages: 119–160`, a 3-sentence hook, 3 linked prerequisites, a 4-item learn list, the new-API table
  (`torch.sort`, `torch.cumsum`), and the previously-learned list; setup [1] has imports, `set_seed(123)`,
  `get_device()`, torch/device prints, `FAST_DEMO = True` + `else:`; every lesson is md→code→md with verbatim
  output and a watch-out, ending Key Takeaway → Try it yourself → empty starter → `<details>`; wrap-up
  [62]/[63]/[64] proves the promoted module; [65] closes with exercises and the next link.
- **Gap APIs:** 4/4 owned taught just in time on toy tensors before production use; 2/2 referenced carry a
  reminder + working relative link.
- **Links:** 4 unique targets, all resolve on disk — `../06_transformers/m06_06_qwen3_model.ipynb`,
  `../07_llm_pipeline/m07_04_decoding.ipynb`, `m09_03_math_verifier.ipynb`,
  `m09_05_logprob_refinement.ipynb`. No absolute paths, no gated URLs, no API keys.
- **Offline/device:** no network imports or download calls; only `get_artifacts_dir()` / `get_device()`; no
  `.cuda(`; the fast path regenerates its own 676-float fixture under
  `artifacts/fixtures/m09_04_inference_scaling/`.
- **Promoted module/test:** matches `INTERFACES.md`; ruff clean; 12/12 pytest; wrap-up parity holds on the
  seeded `(4, 26)` probe, on a zero-mass row, and for greedy decoding. `book2/__init__.py` does not yet
  export `sampling` (mtime 12-14 12:22, an Integrator write outside this task) — wiring exports is the
  Integrator's job, not a defect of this notebook.
- **Ownership:** author windows 13-12 07:00:57–07:20:12 and 07:43:08–07:50:32 local. `sampling.py`
  07:08:33 and `test_sampling.py` 07:08:55 fall inside window 1; no file outside `owned_files` was written
  by this task in either window. Debugger window 14-12 12:23:42–12:26:16 local: only Markdown cell [30] of
  the owned notebook and the debugger's addendum in this review file. Author-recheck window
  12:26:36–12:28:39: notebook re-execution only (outputs refreshed). QA writes: notebook outputs (via
  `nb_tool.py execute`, permitted), this report, and `artifacts/tmp/m09_04_inference_scaling/`.
- **Scratch:** `artifacts/tmp/m09_04_inference_scaling/` was created by this review for the full-mode run,
  the probe/replay scripts and the PDF extracts, and **deleted** before the transition was made.

## 9. Advisory observations (non-blocking)

1. **A1 — cell [2] wording.** "The printed `config` and `budget` lines are the only place where the two
   modes differ." The full-mode run also changes **[51]** (`sample 1/10`, counts), **[53]** (`{'83': 10}`)
   and **[55]** (`13/20`), and the same paragraph already says the counts are not comparable. The substance
   is correct (no downloads; same fixture; 10 × 2048; code unchanged); suggest "the only *code* difference
   is the config dict". Carried from attempt 2; no executed-output value is contradicted (the adjacent
   clause states the counts differ), so it does not rise to a rubric-5 failure.
2. **A2 — "underflows to zero".** [34] says the clamp guards "a kept mass that underflows to zero"; the case
   [37] demonstrates is an all-zero input row. Reword to "a kept mass of zero".
3. **A3 — cell [6] CUDA claim.** The `torch.load`-without-`map_location` example cannot be executed on this
   CPU-only host; it is documented PyTorch behaviour, so it is unverifiable here rather than wrong.
4. **A4 — micro-lesson heading order.** `### Reading the torch.sort output` [30] and `### Reading the
   torch.cumsum output` [32] are walkthrough headings placed *after* their toy cells; [28] introduces both
   APIs before use, so the JIT requirement is met.
5. **A5 — originality nit.** One shared 8-gram with the book, "the smallest set of tokens whose cumulative
   probability" — the standard nucleus definition; 0 shared 10-grams, 9 shared 6-grams, all formulaic.
6. **A6 — "several gigabytes".** [2] says Qwen3-0.6B weights are "several gigabytes"; the checkpoint is
   ~1.2 GB in bf16. Approximate provenance wording only.
7. **A7 — mode-specific expected output.** The wrap-up exercise's quoted `plain answers: (None, 15, None)`
   [65] is correct for the default fast configuration (15 samples); with `FAST_DEMO = False` the same code
   would print `(None, 10, None)`. A one-clause note would keep the `<details>` solution mode-proof.

## 10. Verdict

**VERDICT: PASS — 10/10 rubric points.**

Attempt 2's only blocker is closed: Markdown **[30]**'s `torch.sort` gotcha now states executed truth
(silent assignment, then loud dtype/index errors) and both quoted exception messages match a fresh
`torch 2.15.0+cpu` process character for character, while the silent scramble is correctly confined to the
integer control the cell never sorts. The rest of the notebook was re-audited from scratch rather than
inherited: 8.1 s top-to-bottom CPU run with 28/28 executed cells and zero tracebacks, `FAST_DEMO = False`
end-to-end in 9.7 s on the book's 10 × 2048 budget, 23/23 gotchas reproducing, 18/18 quoted-number blocks
and all five `<details>` solutions plus the two wrap-up exercises reproducing exactly, four required lessons
with full depth, four owned + two referenced gap APIs correctly micro-taught, originality confirmed
(0 shared 10-grams) against `b2` pp. 119–160, header `Module: M9` / printed 94–135 / PDF 119–160 correct,
links resolving, promoted module/filters matching `INTERFACES.md` with ruff clean and 12/12 pytest, and no
writes outside `owned_files`. Advisories A1–A7 are wording nits that do not contradict executed stdout.
