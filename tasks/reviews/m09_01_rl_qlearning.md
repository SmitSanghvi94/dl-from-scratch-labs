# QA Review — `m09_01_rl_qlearning` (M9.1 · Reinforcement Learning and Q-Learning) — attempt 3

| Field | Value |
| :--- | :--- |
| Task | `m09_01_rl_qlearning` — "M9.1 Reinforcement Learning and Q-Learning" (module **M9**, book `dl`, wave 6, priority 50) |
| Notebook | `09_reasoning_rl/m09_01_rl_qlearning.ipynb` |
| Promoted module / test | none (`promoted_module: null`, `test_file: null`) — no ruff/pytest/wrap-up parity cell applies |
| Revision under review | attempt 3: `author-wf11` → `author-wf12` → debugger `dbg-m09-01-1` (root-cause fix) → author recheck `author-recheck-m09-01` (`in_progress → review` at 2026-12-12T18:47:48Z, reported 8.5 s) |
| QA agent | `qa-m09-01-final` — **fresh independent reviewer**: `author_history[-1] = author-recheck-m09-01` ≠ this agent; this agent wrote no notebook cell before this review |
| Claimed at | 2026-12-12T18:49:39Z (`review → in_review`, `attempts: 3`, `max_attempts: 3`) |
| PDF slice audited | `dl` PDF pages **588–614** (printed 558–584), plus 615–630 for the originality cross-check |
| Verdict | **VERDICT: PASS — 10/10 rubric points** |

**Summary.** Attempt 3 is clean. The notebook executes top-to-bottom on CPU in **8.4 s** with
zero tracebacks, and a fresh-process replay of all **30** code cells reproduces the stored
stdout **byte-identically (30/30, 0 mismatches)**. All four required lessons are present and
fully built (12,801 Markdown words, 19 `Watch out` callouts, 4 ASCII diagrams, 5 `<details>`
blocks, exactly 4 starter cells), the three owned gap APIs each get a toy micro-lesson before
production use, and the prose contains **0** shared 8-grams with `dl` 588–614 (also 0 vs
588–630).

The three claims that blocked attempt 2 and the three optional advisories the debugger fixed
all **reproduce exactly** on re-measurement under the notebook's own seeded learner:

1. **[34] `epsilon = 0.0`** — measured over the notebook's `train_q(0.0, episodes=300, seed=11)`:
   **10,057** environment steps, `up` **4,956**, `down` **5,005**, `left` **1**, `right` **95**,
   **101** `+1` rewards, **4** `-0.1` wall bumps, **7** nonzero entries; the learned table's
   greedy policy is exactly `['right', 'down', 'down', 'up', 'up', 'up']` and its greedy
   episode is `(0.0, 20, 4)` taking `right, down, up, down…` over states `0 → 1 → 4 → 1…`
   for 20 zero-reward steps. A fresh empty table measures **`(-2.0, 20, 0)`** — twenty `up`
   presses, twenty `-0.1` bumps — which is the number the gotcha now quotes. Every number in
   the cell matches to the digit.
2. **[40] fixture disclosure** — with `FAST_DEMO = False` the setup cell **[41]** reads
   **no** fixture (`fixture: none (full scale draws fresh tiles every game)`, `TILE_SEQUENCE:
   None`, **0** `json.loads` calls) and every game is built with `tile_sequence=None,
   tile_seed=None`, so each `restart()` draws fresh tiles (measured first tiles over four
   restarts: `[0, 2, 1, 3]`); three full-scale training games ran with `json.loads`/`json.dumps`
   patched to raise — no fixture access. The stale-cache probe **[45]** still reads the
   on-disk cache (`cached tile count: 50`), and **[40]** now discloses exactly that as "the
   one deliberate exception … never feeds the training loop". The claim is true as written.
3. **[40] tile diagram** — the drawing is right-side up. Measured by dropping each tile on an
   empty 4×4 board through **[47] `drop_tile`** and printing `render(board)`: tile 1 orient 0 =
   `#...` over `.#..`; tile 2 orient 0 = `#...` over `##..`; tiles 0 orient 0/1 and tile 3 also
   match their spans. The quoted footprints in the new sentence are exact.
4. **[42]/[61]/[68] advisories** — **[42]** now attributes measurement to the probe only;
   **[61]**'s "very first game drops all three of its tiles into column `0`" measures exactly
   3 placements, all column 0, overflow at `tile_count` 3, reward `-100`; **[68]**'s "Four
   transitions before the last — the fifth printed row" is exactly `rows[4]` (`r = 1.0`,
   `G = 11.00`; `rows[5]` is `G = 12.00`, the next one back).

No rubric point fails. No notebook cell, `src/`, `tests/`, `books/`, or governance file was
edited by QA; the only repository writes are this report, the refreshed notebook outputs from
the single `execute`, and gitignored artifacts produced through `get_artifacts_dir()`.

## 1. Commands executed (verbatim results)

```text
$ uv run python scripts/task_ctl.py claim --role qa --agent qa-m09-01-final \
      --task-id m09_01_rl_qlearning --json
→ "claimed": {"status": "in_review", "claimed_by": "qa-m09-01-final",
              "claimed_at": "2026-12-12T18:49:39Z", "attempts": 3,
              "author_history": ["author-wf11-m09_01_rl_qlearning",
                                 "author-wf12-m09_01_rl_qlearning",
                                 "author-recheck-m09-01"]}

$ uv run python scripts/nb_tool.py execute 09_reasoning_rl/m09_01_rl_qlearning.ipynb \
      --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\09_reasoning_rl\m09_01_rl_qlearning.ipynb
         in 8.4s (device=cpu, timeout/cell=60s)                        [exit 0]
QA wall clock (Stopwatch around the call): 9.51 s

$ uv run python scripts/nb_tool.py validate 09_reasoning_rl/m09_01_rl_qlearning.ipynb \
      --require-executed
PASS 09_reasoning_rl\m09_01_rl_qlearning.ipynb (kernel=llm-reasoning-lab, code=30, cells=73)
                                                                      [exit 0]

$ uv run python scripts/nb_tool.py stats 09_reasoning_rl/m09_01_rl_qlearning.ipynb --json
→ see §3                                                               [exit 0]

$ uv run python scripts/nb_tool.py read-outputs 09_reasoning_rl/m09_01_rl_qlearning.ipynb \
      --max-chars 100000
→ 30 code cells, execution counts 1…30, all values reproduced (§5–§8)   [exit 0]

# Fresh-process replay harness (no notebook edits): exec-ed every code cell in order and
# compared captured stdout with the stored outputs → 30/30 byte-identical, 0 mismatches.
# Instrumented replays (task-private scripts in %TEMP%, none in the repo):
#   (a) [34] epsilon=0.0 dynamics via wrapping ns["step"] around the notebook's own train_q;
#   (b) tile footprints via the notebook's own drop_tile/render;
#   (c) FAST_DEMO=False in-memory flip of the setup cell, with json.loads/json.dumps guarded;
#   (d) the 1000-game run with teleport/drop_tile spies (Q-table bit-identical afterwards);
#   (e) the [67]/[68] replay sweep and the [71] solution.
# Re-executed the 5 <details> solution/exercise snippets → 5/5 match their quoted output.
```

No `git` command was run (task instruction). Verified repository writes by QA: this report,
`09_reasoning_rl/m09_01_rl_qlearning.ipynb` outputs (00:19:52), and
`artifacts/m09_01_rl_qlearning/q_table.pt` (regenerated by executing the notebook's own
`torch.save`). The fixture `tile_sequence.json` was **reused, not rewritten** (mtime
2026-12-12 20:45:27 unchanged).

## 2. Runtime

| Measurement | Value |
| :--- | :--- |
| `nb_tool execute` (device=cpu, timeout/cell=60 s) | **8.4 s** |
| QA wall clock (Stopwatch around the call) | **9.51 s** |
| Author-reported duration (`last_duration_sec`) | 8.5 s |
| Ceiling (`requires_fast_demo: false`; 60 s advisory) | 60 s — met by 7.1× |

No cell approached the 60 s per-cell timeout. The run is deterministic: a fresh replay of all
30 code cells reproduced every printed byte exactly.

## 3. `stats` snapshot (verbatim)

```json
{
  "total_cells": 73,
  "markdown_cells": 43,
  "code_cells": 30,
  "markdown_words": 12801,
  "avg_words_nontrivial_markdown": 297.7,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 30,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "09_reasoning_rl\\m09_01_rl_qlearning.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

`nbformat 4.5`; kernel `{"display_name": "Python (llm-reasoning-lab)", "name":
"llm-reasoning-lab"}`; `language_info` python 3.12.12; execution counts `1…30` contiguous;
output types `stream/stdout` + `display_data × 1` (**[62]**, the figure); **0 stderr streams,
0 error outputs**.

## 4. 10-point rubric table

| # | Rubric point | Verdict | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → `PASS … (kernel=llm-reasoning-lab, code=30, cells=73)`, exit 0. `nbformat 4.5`; exec counts `1…30`; 0 error outputs, 0 stderr streams. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s when `requires_fast_demo` | **PASS** | `EXECUTED … in 8.4s (device=cpu, timeout/cell=60s)`, exit 0; QA wall **9.51 s**; `tracebacks: 0`; fresh replay of all 30 code cells matched stored stdout **30/30, 0 mismatches**. |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail, no stub markers, no >40-line undigested wall | **PASS** | Exact headings: **[2]** `## 9.1 Markov decision processes`, **[14]** `## 9.2 Q-learning and the Bellman update`, **[27]** `## 9.3 Epsilon-greedy exploration`, **[40]** `## 9.4 Playing Tetris with tabular Q-learning`. Markdown **12,801** words (floor 1,600 for 4 lessons); per-lesson prose **1,653 / 2,020 / 2,095 / 6,629** (tail lesson is the largest); code cells per lesson **5 / 5 / 5 / 14** (including the starter). `stub_markers: []`. Longest code cell **40 lines** (**[43]**, at the ceiling with an explicit justification in **[44]**); **[31]** (30 lines) justified in **[32]**, **[53]** (30 lines) justified in **[54]**; no cell over 40. |
| 4 | Every `owned_gap_apis` API has a toy micro-lesson before production use; every `referenced_gap_apis` has a reminder + working link | **PASS** | 3/3 owned: **Q-learning** — **[15]** `### Just-in-time micro-lesson: Q-learning` + toy two-state/two-update cell **[16]** (prints shape/dtype/device) + walkthrough **[17]**, *before* the production sweep **[18]**; **epsilon-greedy** — **[28]** + 1,000-coin toy with per-action counts **[29]** + **[30]**, *before* the learner **[31]/[33]**; **replay buffer** — **[64]** + capacity-3/5-push toy **[65]** + **[66]**, *before* the production sweep **[67]**. Referenced: `torch.tensor` reminder + link in **[28]** → `../part0_pytorch_foundations/02_tensors.ipynb` (**resolves**); `torch.argmax` reminder + link in **[15]** → `../part0_pytorch_foundations/07_training_loop.ipynb` (**resolves**, and that notebook teaches `torch.argmax`); both listed in **[0]**. See advisory A5 on owner metadata. |
| 5 | Every non-starter code cell followed by an accurate walkthrough whose cited shapes/numbers match stdout, with a concrete gotcha that **reproduces** | **PASS** | 19 `> **Watch out:**` callouts ([6],[8],[10],[17],[19],[23],[30],[34],[36],[42],[46],[50],[52],[54],[56],[61],[63],[66],[68]) — **all** re-measured in a fresh process and all reproduce (§5, §6). The three previously blocking claims now match exactly: **[34]** counts/policies/episodes, **[40]** fixture disclosure, **[40]** tile footprints. 24 direct quoted-output blocks matched the preceding cell's stdout; the 5 `<details>` expected-output blocks were re-executed and match (§7, §8). |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | **PASS** | **[11]** Key Takeaway + `### Try it yourself` → starter **[12]** → `<details>` **[13]**; **[24]** → **[25]** → **[26]**; **[37]** → **[38]** → **[39]**; **[69]** → **[70]** → **[71]**; wrap-up `<details>` exercises **[72]**. `details_blocks: 5`; starter cells exactly `[12, 25, 38, 70]` (comment-only). All five solution/exercise snippets re-executed and match their quoted output (§8). |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | Originality vs `dl` PDF 588–614: notebook Markdown **13,348** tokens vs PDF **8,850**; shared **6-grams 5** (code-like fragments such as `self q table old state action`), **8-grams 0**, **10-grams 0**, **12-grams 0**; **0** of 488 notebook sentences (≥10 words) appear verbatim in the PDF. Also **0** shared 8-grams against PDF 615–630 and against the union 588–630. ASCII diagrams: **4** — **[2]** agent↔environment loop, **[14]** Q-table rows/one update, **[27]** epsilon coin branch, **[40]** tile catalogue (≥1 per lesson, ≥3 total). LaTeX balanced: single-`$` counts `12/4/32/4/4/2/4` on **[2]/[10]/[14]/[23]/[27]/[36]/[68]`, all even; `$$` pairs on **[14]** and **[68]**. No duplicate Markdown cells and no ≥60-character sentence repeated across cells. No DQN content (module split respected; forward pointer only). |
| 8 | Artifact I/O uses `get_artifacts_dir()`; device uses `get_device()`; `FAST_DEMO = True` and faithful `else:` both valid when required | **PASS** | **[1]** `set_seed(123)`, `DEVICE = get_device()`, prints `torch: 2.15.0+cpu` / `device: cpu`; **[41]** `FIXTURE_DIR = get_artifacts_dir("fixtures/m09_01_rl_qlearning")`; **[60]** `get_artifacts_dir("m09_01_rl_qlearning") / "q_table.pt"`. The `else:` branch (200,000 games, ε=0.001, `tile_seed=None`, replay capacity 1,000,000) is valid Python and genuinely wired: it executes in-memory, prints `fixture: none (full scale draws fresh tiles every game)`, **[41]** sets `TILE_SEQUENCE = None`, and **[49]/[53]/[60]/[67]** construct the game with `tile_sequence=None, tile_seed=None` (measured: fresh tiles per restart). All `torch.rand`/`torch.randint` draws pass a private `generator=`; all `random.Random` uses carry an explicit seed (`123456`, `None`, or the `or 0` fallback); **0** unseeded global `random`/`np.random` calls; **0** network imports/URLs; no `.cuda(`, no `sys.path`, no `os.chdir`, no absolute paths. |
| 9 | Strict file ownership; promoted module/test (if any) match `INTERFACES.md`, pass ruff + pytest, and match the inline implementation | **PASS** | Task has `promoted_module: null` / `test_file: null` — no module, test, or wrap-up parity cell is required, and none exists; ruff/pytest are therefore not applicable. Ownership: the only task-owned path is `09_reasoning_rl/m09_01_rl_qlearning.ipynb` (QA-refreshed 00:19:52); no other task file was written in the author-recheck window 18:33–18:47Z (00:03–00:17 local). The debugger's only prose write is the sanctioned root-cause section in this report (`.agents/roles/debugger.md`, Case A); all its notebook edits were Markdown-only `replace-cell` calls. |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11 19:12 (b1/b2) and 2026-12-12 13:13 (`dl`) — all predate the 18:13Z debugger claim. Governance not written by this task's workers: `AGENTS.md` 13:22, `CURRICULUM.md` 13:21, `pyproject.toml`/`uv.lock` 13:22, `common.py`/`test_common.py` 2026-12-11 19:25; `STYLE_GUIDE.md` 18:13:50Z and `INTERFACES.md` 22:17 / `PROGRESS.md` 00:30 render are Orchestrator/Integrator writes outside the author/debugger windows. `artifacts/tmp/m09_01_rl_qlearning/` **does not exist**; `tasks/requests/` is empty; the fixture (150 B) was reused, not rewritten. |

**Result: 10/10 PASS → VERDICT: PASS.**

## 5. Re-verification of the claims the debugger fixed (attempt-2 F1–F3 / D1–D5)

Cell numbers are 0-based notebook indices. Every measurement below comes from a fresh process
that re-executes the notebook's own cells and seeds; the only instrumentation wraps
`ns["step"]`, `TetrisGame.teleport` or `drop_tile` to count, never to re-implement.

### 5.1 — [34] `epsilon = 0.0` walkthrough — **REPRODUCES exactly**

The cell now claims: "across the `300` episodes it took `10,057` environment steps, pressing
`up` `4,956` times and `down` `5,005` times (plus `left` `1` and `right` `95`), and it
collected `101` `+1` rewards while bumping a wall only `4` times", plus the learned greedy
policy `['right', 'down', 'down', 'up', 'up', 'up']` and the `0 → 1 → 4 → 1 …` cycle.

Measured on `train_q(0.0, episodes=300, seed=11)` with `step` wrapped:

| Quantity | Claimed in [34] | Measured |
| :--- | ---: | ---: |
| environment steps | 10,057 | **10,057** |
| `up` / `down` / `left` / `right` | 4,956 / 5,005 / 1 / 95 | **4,956 / 5,005 / 1 / 95** |
| `+1` rewards | 101 | **101** |
| `-0.1` wall bumps | 4 | **4** |
| nonzero entries | 7 | **7** |
| greedy policy of the ε=0 table | `['right','down','down','up','up','up']` | **identical** |
| greedy episode | `(0.0, 20, 4)` | **`(0.0, 20, 4)`** |
| episode actions / states | `right, down, up…`; `0→1→4→1…` | **`['right','down','up','down',…]`; `[0,1,4,1,4,…,4]`** (20 steps, end state 4, all rewards `0.0`) |

The full 10,057-step reward histogram is `{1.0: 101, 0.0: 9,951, -0.1: 4, -1.0: 1}` — the
learner is plainly **not** stuck on action 0 (the attempt-2 F1 mechanism), it sees `+1` 101
times, and the `0.0` episode is the trained table's harmless two-state cycle.

### 5.2 — [34] gotcha: empty-table episode — **REPRODUCES**

`evaluate_policy(torch.zeros((6, 4)))` measures **`(-2.0, 20, 0)`** with all 20 actions `up`
(twenty `-0.1` wall bumps), exactly as the gotcha quotes. The gotcha explicitly separates it
from the trained table's `(0.0, 20, 4)` cycle, which is the correct distinction.

### 5.3 — [40] `FAST_DEMO = False` fixture disclosure — **TRUE as written**

With the setup cell's `FAST_DEMO` flipped to `False` in memory (no file edit):

```text
# [1] → episodes: 300 | games: 200000 | max_tiles: 50 | epsilon: 0.001
# [41] →
tiles: 4
orientations per tile: [2, 2, 4, 1]
fixture: none (full scale draws fresh tiles every game)
TILE_SEQUENCE: None
# [41] json.loads calls: 0
# [45] → cached tile count: 50
#        max_tiles 60 -> IndexError at tile_count 50: list index out of range
#        max_tiles 40 -> gameover at tile_count 40, no error
# [49] game.tile_sequence is None: True | tile_seed: None
# first tile after four restarts: [0, 2, 1, 3]      (fresh Random(None) per game)
# 3 full-scale training games with json.loads/json.dumps raising: no fixture access
```

So "the games read no fixture at all" is true of both the setup cell and the training games,
and the stale-cache probe **[45]** — the one place that opens the JSON — is disclosed in
**[40]** as "the one deliberate exception … it never feeds the training loop". Attempt-2 F2 is
fixed, and the wiring fix (games constructed with `tile_sequence=None`) is intact.

### 5.4 — [40] tile ASCII diagram — **RIGHT-SIDE UP**

Measured footprints, dropping each orientation on an empty 4×4 board with **[47]** and printing
`render(board)` (ceiling first, floor last):

| Tile | Orientation | Spans | Measured footprint | Drawn picture |
| ---: | ---: | :--- | :--- | :--- |
| 1 | 0 | `((1,2), (0,1))` | `#...` / `.#..` | upper-left `#`, lower-right `#` ✓ |
| 2 | 0 | `((0,2), (0,1))` | `#...` / `##..` | top-left `#`, base both columns ✓ |
| 0 | 0 | `((0,2),)` | `#...` / `#...` | vertical pair, column 0 ✓ |
| 0 | 1 | `((0,1), (0,1))` | `##..` (base row only) | horizontal pair ✓ |
| 3 | 0 | `((0,2), (0,2))` | `##..` / `##..` | 2×2 square ✓ |

The sentence under the diagram quotes exactly `#...` over `.#..` (tile 1) and `#...` over
`##..` (tile 2), and the span captions match PDF 592 Listing 13-1 byte-for-byte.

### 5.5 — [42], [61], [68] advisories — **fixed and verified**

- **[42]** "The probe that follows the game class measures …" — **[43]** only defines the class
  (its source contains no `print(`); **[45]** measures. ✓
- **[61]** "the very first game drops all three of its tiles into column `0` and overflows the
  ceiling" — measured placements `[(0,0,True), (0,0,True), (0,0,True)]`, `tile_count 3`,
  `reward -100`, `gameover True`. ✓
- **[68]** "Four transitions before the last — the fifth printed row — a drop paid `1.0`, and
  the return has grown to `11.00`" — measured `rows[4]` is 4 transitions before the last,
  `Q=11.00 r=1.0 G=11.00`; `rows[5]` is `G=12.00`. ✓

## 6. Gotcha / behavioural re-run ledger (all 19 reproduce)

| Cell | Claim under test | Measured result | Status |
| ---: | :--- | :--- | :--- |
| 6 | Reward table is indexed by (state, action): row 0 `up = -0.1`, `right = 0.0`; dtypes | `NEXT_STATE/REWARD/DONE = (6,4)` int64/float32/bool; `REWARD[0] = [-0.1, -1.0, -0.1, 0.0]` | REPRODUCES |
| 8 | Blocked move returns the same state and still charges `-0.1`; always pressing `up` never moves the state and the running return keeps shrinking | `step(0,0) = (0, -0.1, False)` every time; returns `-0.1, -0.19, -0.271, -0.3439, -0.4095` | REPRODUCES |
| 10 | The two bumps are `up`@state 0 and `right`@state 2; last bump contributes `0.9**5 * -0.1 = -0.059` | trajectory `[0,0,1,4,1,2,2]`, actions `up,right,down,up,right,right`, rewards `[-0.1,0,0,0,0,-0.1]` | REPRODUCES |
| 17 | Round-1 target bootstraps from the table: `1 + 0.9·2 = 2.8`, `Q[0,0] 0.5 → 1.65` | `0.5 + 0.5·(2.8−0.5) = 1.65` | REPRODUCES |
| 19 | `argmax` on row 1 returns column 1 (tie `down`/`right` at 0.9); an all-zero table reports action 0 | row 1 `[0.7100, 0.9000, 0.7290, 0.9000]` → 1; `argmax(zeros(4)) = 0` | REPRODUCES |
| 23 | `gamma=1.0` self-loop diverges; `gamma=0.9` settles toward 10 | `20.0`; `8.7842`; ceiling `10.0`; `(1−0.9**20)/0.1 = 8.784233` | REPRODUCES |
| 30 | 196 exploratory turns; counts `[51,48,852,49]`; `804 + 48 = 852`; `148/1000 = 0.148 < 0.2` is a systematic underestimate | identical; `51+48+49 = 148`; `1000 − 196 = 804` | REPRODUCES |
| 34 | ε=0 walkthrough + empty-table gotcha | see §5.1–5.2 | REPRODUCES |
| 36 | Decay counts `[285, 142, 27]`; floor `0.05` = "one turn in twenty" | identical; ε at episode 299 = `max(0.05, 0.9·(1−299/300)) = 0.05` | REPRODUCES |
| 42 | Fixture is a cache (exists-guard); fast path reads 50 tiles; full-scale setup reads none | 150 B / 50 ints / first ten `[2,0,1,0,0,0,2,0,0,1]`; regenerable from `tile_seed=123456`; `FAST_DEMO=False` → 0 reads | REPRODUCES |
| 46 | Stale fixture both directions: `max_tiles 60` → `IndexError … list index out of range` at `tile_count 50`; `max_tiles 40` → silent gameover at 40 | identical | REPRODUCES |
| 50 | `floor row sum: 2` because the hole is `-1`; one cleared line pays 1 | `##.#` sums to `2`; `reward for the drop: 1`; board `..#.` | REPRODUCES |
| 52 | Two lines pay 10; `-90 = +10 − 100` is the episode total | `10`, `-100`, `gameover: True | total reward: -90` | REPRODUCES |
| 54 | Derived widths; 4,194,304 entries ≈ 16 MB; `bin()` drops leading zeros and they are free | `positions 4 | orientations 4 | actions 16`; `4194304·4 = 16777216 B`; `'0'+'1010' = '00'+'1010' = 10`; `bin(0) → 1`, `bin(3) → 2` | REPRODUCES |
| 56 | Book's additive `Q[old, action] += -50`: picks `[2,2,0,0]`, breaks after 2 wasted turns; a bigger penalty breaks it in fewer turns; no update never breaks | picks `[2,2,0,0]`; `-150` penalty → `[2,0,0,0]` (1 turn); no-update → `[2]` over 200 | REPRODUCES |
| 61 | First game all column 0 + overflow; `548 = 1000−452` overflowed; `12.19 − 100 = −87.81`; 85 visited rows | `[(0,0),(0,0),(0,0)]`, overflow at 3; 548; `12.19−100 = −87.81`; 85 | REPRODUCES |
| 63 | `951 = 1000−50+1`; `-38 = 62−100`, `-71 = 29−100`; 21 at −100 in the first 200, 200 at 62 in the last 200; mean lags ≈ half the window | 951; the single −38 game banked 62 line points then died, −71 games banked 29; 21 / 200; window 50 → lag ≈ 24.5 | REPRODUCES |
| 66 | `len(buffer)` reports stored, not seen: capacity 3, 5 pushes → `3`, states `[2,3,4]` | identical | REPRODUCES |
| 68 | Reversed sweep; the fifth printed row is 4 transitions before the last; `mean |Q−G| 2.7366` | `rows[4]: Q=11.00 r=1.0 G=11.00`; `rows[5]: G=12.00`; `2.7366` | REPRODUCES |

## 7. Quoted-output cross-check

The notebook has **29 Markdown cells with fenced blocks**: **4 ASCII diagrams**
([2], [14], [27], [40]), **5 solution/exercise expected outputs** ([13], [26], [39], [71], [72]),
and **24 executed-output citations** in walkthroughs. A fresh replay of all 30 code cells
reproduced the stored stdout **byte-identically (30/30)**, and every quoted block was compared
against it programmatically: **0 mismatches**. The 24 direct citations each match the stdout of
the immediately preceding code cell ([06], [08], [10], [17], [19], [21], [23], [30], [34],
[36], [42], [46], [50] ×2, [52] ×2, [54], [56], [61], [63], [66], [68]); the 5 solution blocks
were re-executed (§8).

Every backticked numeric claim (182 tokens) was located in stdout or re-derived:

| Markdown value | Cell | Measurement | Status |
| :--- | ---: | :--- | :--- |
| `torch: 2.15.0+cpu`, `device: cpu`, config line | 1 | identical | MATCH |
| `NEXT_STATE: (6, 4) torch.int64`, `REWARD … float32`, `DONE … bool` | 6 | identical | MATCH |
| `trajectory: [0, 0, 1, 4, 1, 2, 2]`, returns `-0.159` / `-0.2` | 10 | identical | MATCH |
| `round 1: target=2.8, 0.5 -> 1.65`, `toy_q: (2, 1) torch.float32 cpu` | 17 | identical | MATCH |
| `greedy policy: ['right', 'down', 'down', 'right', 'right', 'up']` | 19 | identical | MATCH |
| `Q(start, right): measured 0.8100 | analytic 0.81` (+0.9/1.0) | 21 | identical; float32 `0.80999994` | MATCH |
| `gamma=1.0 … 20.0`, `gamma=0.9 … 8.7842`, ceiling `10.0` | 23 | identical | MATCH |
| `exploratory turns: 196 of 1000`, `[51, 48, 852, 49]`, `0.148` | 30 | identical | MATCH |
| `epsilon=0.0 nonzero entries=7 greedy episode=(0.0, 20, 4)` (0.2/1.0 → 24) | 34 | identical | MATCH |
| `[285, 142, 27]`; `after only 5 episodes: (-2.0, 20, 0) … 8` | 36 | identical | MATCH |
| `orientations per tile: [2, 2, 4, 1]`, `length: 50`, first ten | 42 | identical | MATCH |
| `cached tile count: 50`; IndexError at 50; gameover at 40 | 46 | identical | MATCH |
| `positions: 4 | … | actions: 16`, `states: 262144 | Q-table entries: 4194304`, `encoded state: 131072` | 54 | identical | MATCH |
| `positions 4 / 16 / 4194304` etc. re-derived | 54 | `2·2**16 = 131072`; `4,194,304·4 = 16,777,216` | MATCH |
| `with penalty picks: [2, 2, 0, 0]`; `without any update: [2] over 200` | 56 | identical; `-150` → `[2,0,0,0]` | MATCH |
| `-87.81`, `62.0`, `452 of 1000`, `overflowed: 100`, `21`, `12.19`, `85 of 262144` | 61 | identical; instrumented rerun bit-identical | MATCH |
| `951`, `-98.7`, distinct-reward list, `21 | … 200` | 63 | identical | MATCH |
| `Q= 0.00 / 10.00 / 11.00`, `mean |Q - G| 2.7366` | 68 | identical | MATCH |
| `10,057`, `4,956`, `5,005`, `101`, `4`, `-5.0`, `200,000`, `548`, `79`, `19,683`, `16,777,216` | 34/40/61/72 | instrumented measurements (§5.1), code constants, full-scale config, `1000−452`, `100−21`, exercise outputs | MATCH |

## 8. Solution / exercise snippets re-executed

| Solution cell | Quoted output | Fresh measurement | Status |
| ---: | :--- | :--- | :--- |
| 13 | `path: [0, 1, 2, 5]`, `actions: ['right', 'right', 'down']`, `return: 0.81` | identical | MATCH |
| 26 | `Q(0, right): 0.81`, `Q(1, right): 0.9`, `ratio: 0.9`, `one factor of gamma apart: True` | identical | MATCH |
| 39 | `epsilon=0.05: (1.0, 3, 5) | nonzero=19`, `epsilon=0.8: … | nonzero=24` | identical | MATCH |
| 71 | `game length: 50 | transitions kept: 8`, `rewards kept: [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 10.0, 0.0]` | identical | MATCH |
| 72 (Ex. A) | `19683`, `262144`, `16777216` | identical (`3**9`, `2**18`, `2**18·16·4`) | MATCH |

## 9. Lessons, gaps, PDF fidelity, artifacts, offline, links, ownership

- **required_lessons:** all four present verbatim (headings `[2]`, `[14]`, `[27]`, `[40]`); no
  tail compression (9.4 = 6,629 words, 14 code cells — the largest lesson).
- **Module:** header says **M9 · RL and Reasoning Models**; notebook lives in
  `09_reasoning_rl/`; `CURRICULUM.md` line 194 maps `m09_01_rl_qlearning` → M9.1, path
  `09_reasoning_rl/m09_01_rl_qlearning.ipynb`, **DL crash course pp. 588–614** — an exact match
  with the task manifest (`page_start 588`, `page_end 614`, `printed_pages 558-584`).
- **Header page labels:** `Printed pages: 558–584 · PDF pages: 588–614` is correct — PDF page
  588's footer reads `558 Chapter 13` and PDF page 614's footer reads `584 Chapter 13`
  (offset +30). (The delegation brief's "printed 558–600 / PDF 588–630" matches neither the
  manifest, nor CURRICULUM, nor the PDF footers; the notebook is right and the brief is stale —
  pages 615–630 are the `m09_02_dqn` slice.)
- **PDF fidelity (all verified against `dl` 588–614):** Bellman equation 13.1 and update 13.2
  (PDF 589) = the two display equations in **[14]**; `TILES` spans = Listing 13-1 data
  (PDF 592) byte-for-byte; scoring `10 ** (removed_lines - 1)` and overflow `-100` =
  Listing 13-5 (PDF 598) = **[47]**; `Tetris(rows=4, cols=4, max_tiles=50, random_seed=123456)`
  (PDF 598) and `random_seed=None` → fresh random tile per placement (PDF 597) = **[41]**'s two
  branches; `QLAgent(qltetris, games=1_000, epsilon=0, alpha=0.2, gamma=1)` (PDF 611) = fast
  config; `QLTris(... random_seed=None)` + `games=200_000, epsilon=0.001` (PDF 614, Listing 13-21)
  = the `else:` branch; `262,144 × 16 = 4,194,304` (PDF 611) = **[53]/[60]**; illegal-move rule
  `Q[old_state, action] += -50` (PDF 610, Listing 13-16) = the toy **[55]/[56]**, with the
  notebook's reward-side `-5.0` explicitly stated as a deliberate difference; book exercises
  13-1/13-2 adapted (not copied) into the wrap-up's Exercise A/B.
- **Originality:** 0 shared 8-grams vs 588–614; 0 vs 615–630; 0 vs 588–630; 0 verbatim
  sentences (488 checked). No DQN teaching (correct M9.1/M9.2 split; forward pointer only).
- **Gap APIs:** 3/3 owned micro-taught before use; 2/2 referenced with reminder + working link
  (advisory A5 on the `torch.argmax` owner metadata).
- **Links:** all 9 relative Markdown links resolve on disk —
  `../01_learning/m01_03_regression_batches.ipynb`,
  `../part0_pytorch_foundations/02_tensors.ipynb` (×2),
  `../part0_pytorch_foundations/07_training_loop.ipynb` (×3),
  `m09_03_math_verifier.ipynb`.
- **Offline / device:** `set_seed(123)` before any random tensor; `DEVICE = get_device()` and
  both printed; all `torch.rand`/`randint` draws use private `torch.Generator`s (5 generators,
  all seeded); `random.Random` only with explicit seeds; 0 network imports/URLs; 0 `.cuda(`,
  0 `sys.path`, 0 `os.chdir`, 0 absolute paths, 0 bare `except:`, 0 TODO/FIXME. Fast path
  finishes in 8.4 s.
- **Artifact I/O:** only `artifacts/fixtures/m09_01_rl_qlearning/tile_sequence.json`
  (50 ints, 150 B, mtime 20:45:27 — reused, not rewritten) and
  `artifacts/m09_01_rl_qlearning/q_table.pt` (16,778,793 B), both via `get_artifacts_dir()`.
- **Ownership / cleanup:** see rubric 9/10; no `git` command run.

## 10. Advisories (non-blocking)

- **A1 — [8] wording.** "a reward that never stops shrinking": the per-step reward is a
  constant `-0.10` (measured); what shrinks is the cumulative return (`-0.1, -0.19, -0.271,
  -0.3439, -0.4095`). The operational claim (training curve drifts downwards while the state
  never moves) reproduces, so this is advisory only; "return" would be exact.
- **A2 — [19] wording.** "three actions, return `+1`": the episode's raw reward sum is `+1`
  while its `gamma=0.9` discounted return is `0.81` (as the same lesson states in [21]).
  Not contradicted by stdout; adding "undiscounted" would remove the ambiguity.
- **A3 — [72] "The chessboard-sized game has `19,683` configurations."** The game is
  tic-tac-toe (3×3), not a chessboard; the number `3**9 = 19,683` is right.
- **A4 — [72] "`epsilon=0.0` learned nothing (`(0.0, 20, 4)`)"** — that run leaves 7 nonzero
  entries and learns the zero-value loop described in [34]; "scored nothing" is the exact
  phrasing.
- **A5 — `torch.argmax` link target.** [0]/[15] link
  `../part0_pytorch_foundations/07_training_loop.ipynb`, which teaches `torch.argmax`
  (25 mentions) and resolves; `CURRICULUM.md` line 308 registers `m01_02_mlp_multiclass` as the
  gap-API owner (41 mentions). Metadata mismatch only — the reminder + working link rubric
  requirement is met.
- **A6 — forward link.** [72] links `m09_03_math_verifier.ipynb` and the training-loop notebook
  but not the planned `m09_02_dqn.ipynb` (task `m09_02_dqn`, not yet on disk; content planned
  for PDF 615–630). Acceptable planned forward link.
- **A7 — other tasks' scratch.** `artifacts/tmp/` currently holds scratch from
  `m03_03_transfer_learning`, `m04_01_autoencoders_vaes` and `m05_03_attention_alignment`;
  `artifacts/tmp/m09_01_rl_qlearning/` is absent, so this task's cleanup requirement is met.
  Informational for those tasks' QA.

## 11. Verdict

**VERDICT: PASS — 10/10 rubric points.**

Execution (8.4 s, 0 tracebacks, 30/30 byte-identical replay), structure (4 lessons,
12,801 Markdown words, 19 callouts, 4 diagrams, 5 `<details>`, 4 starter cells, no stub
markers, no code wall above 40 justified lines), gap-API micro-lessons (3/3 owned, 2/2
referenced with working links), anatomy (Key Takeaway + Micro-Exercise + starter + solution in
every lesson), originality (0 shared 8-grams vs 588–614 and 588–630), PDF fidelity, offline
`FAST_DEMO`, artifacts, device seeding, links, and ownership hygiene all pass. Every claim the
attempt-2 review flagged now reproduces exactly under fresh instrumentation, and all 19 gotcha
callouts re-run clean.

Transitioning `in_review → ready_to_integrate` with this report as the evidence record.

---

## Appendix — Debugger root-cause fix (attempt-2 cycle, preserved verbatim)

### Debugger root-cause fix (dbg-m09-01-1)

| Field | Value |
| :--- | :--- |
| Task | `m09_01_rl_qlearning` |
| Debugger | `dbg-m09-01-1` |
| Claim | `blocked → debugging` at `2026-12-12T18:13:58Z` |
| Classification | **Case A** — fixable content bug inside `owned_files` (Markdown claims only; no code, no governance change) |
| Cells changed | `[34]`, `[40]`, `[42]`, `[61]`, `[68]` — Markdown only; all 30 code cells untouched |
| Notebook | `09_reasoning_rl/m09_01_rl_qlearning.ipynb` (patched with `nb_tool.py replace-cell` only) |
| Re-execution | `nb_tool execute --device cpu --timeout 60` → **8.1 s** (wall clock 9.22 s; QA measured 8.4 s) |
| Validation | `validate --require-executed` → **PASS** (`kernel=llm-reasoning-lab, code=30, cells=73`) |
| New status | `debugging → queued`, `--bump-max-attempts 1` |

#### D1 — [34] `epsilon = 0.0` walkthrough (QA F1) — root cause: invented mechanism

The prose asserted a mechanism the learner never exhibits ("stuck repeating action `0` …
bumping the wall forever; it never sees a `+1`") and then used the *trained* table's
`(0.0, 20, 4)` episode as proof of an empty-table claim. Both statements were prose
inventions layered on real numbers.

Re-measured on the notebook's **own** `train_q(0.0, episodes=300, seed=11)` — `step` wrapped
to count actions/rewards, so the loop is not re-implemented:

| Quantity | Measured |
| :--- | :--- |
| environment steps | **10,057** |
| action counts `up / down / left / right` | **4,956 / 5,005 / 1 / 95** |
| reward counts `+1 / -0.1 / -1 / 0.0` | **101 / 4 / 1 / 9,951** |
| greedy policy of the learned table | `['right', 'down', 'down', 'up', 'up', 'up']` |
| greedy episode | `(0.0, 20, 4)` — `right` once, then `down`/`up` alternating; states `0 → 1 → 4 → 1 → …` |
| empty-table `evaluate_policy(torch.zeros((6, 4)))` | **`(-2.0, 20, 0)`** — twenty `up` presses, twenty wall bumps |

Fixed: [34] now says the `0.0` episode is a zero-reward two-state cycle of the *trained*
table, quotes the measured counts above, and keeps the `(-2.0, 20, 0)` episode for the
empty-table gotcha (D2).

**Measurement note for QA (§5/§11 counts differ).** §5/§11 quote `10,495` steps,
`up 5,183 / down 5,222 / right 89 / left 1`, `92` `+1` rewards. Those values do **not**
reproduce on the notebook's learner: `train_q` draws from a private
`torch.Generator().manual_seed(seed)`, and a token-for-token replay of it also yields
`10,057` (tables bit-identical). The quoted `+1 = 92` / `-0.1 = 4` signature **does**
reproduce when the replay draws from the *global* torch RNG seeded by `set_seed(123)`
instead of the private generator: that probe yields `10,484` steps,
`[5,160, 5,220, 1, 103]`, `92` `+1`, `4` `-0.1`, same `(0.0, 20, 4)` and same `7` nonzero
entries. So §11's counts come from a global-RNG replay, not from the notebook's learner.
The notebook now quotes the private-generator values; both measurements agree on the two
facts the walkthrough needs — the agent is **not** stuck on action `0`, and it bumps a wall
only `4` times. To reproduce: wrap `ns["step"]` and call the unmodified
`train_q(0.0, episodes=300, seed=11)`.

#### D2 — [34] gotcha used the wrong episode (QA F2) — fixed

Root cause: same conflation as D1. The gotcha now quotes `(-2.0, 20, 0)` for a fresh
`torch.zeros((6, 4))` table (twenty `up` wall bumps, `-0.1` each) and explicitly separates
it from the trained table's harmless `(0.0, 20, 4)` cycle. "Always action `0`" is now an
accurate statement about the *empty* table only.

#### D3 — [40] "no fixture is read at all" (QA F3) — root cause: scope of the claim

The sentence was true of the setup cell **[41]** (`else:` sets `TILE_SEQUENCE = None`) and
of every game, but false of the unconditional staleness probe **[45]**, which opens
`tile_sequence.json` whenever it exists. Fixed by **qualifying** (QA's second option) rather
than guarding, so the executed output quoted in [46] stays valid: the games "**read no
fixture at all**", and the probe is disclosed as "the one deliberate exception … it opens
the JSON when the file is already on disk, deliberately, to show what a cache whose length
no longer matches `max_tiles` does", never feeding the training loop. [42]'s parallel "there
is no fixture at all" became "the setup cell reads no fixture at all".

Measured with `FAST_DEMO = False` (cells [1],[3],[5],[7],[41],[43],[45] re-executed in a
probe, setup cell's `FAST_DEMO` flipped in memory only):

```text
fixture: none (full scale draws fresh tiles every game)      # [41] else-branch
TILE_SEQUENCE: None
game reads from a list? False                                 # fresh tiles per game
first three fresh-tile draws: [2, 1, 1]                       # Random(None) per restart
cached tile count: 50                                         # [45], the disclosed probe read
max_tiles 60 -> IndexError at tile_count 50: list index out of range
max_tiles 40 -> gameover at tile_count 40, no error
```

#### D4 — [40] tile diagram (QA F4) — root cause: base row drawn on top

`render` prints the ceiling first and the floor last, but the picture was drawn with the
base on top, so tiles 1 and 2 appeared vertically mirrored. Measured footprints (drop each
orientation on an empty 4×4 board with [47] `drop_tile`, then `render`; top line first,
floor last):

| Tile | Orientation | Spans | Measured footprint |
| ---: | ---: | :--- | :--- |
| 1 | 0 | `((1,2), (0,1))` | `#...` / `.#..` |
| 1 | 1 | `((0,1), (1,2))` | `.#..` / `#...` |
| 2 | 0 | `((0,2), (0,1))` | `#...` / `##..` |
| 2 | 1 | `((0,2), (1,2))` | `##..` / `#...` |
| 0 | 0 | `((0,2),)` | `#` / `#` |
| 0 | 1 | `((0,1), (0,1))` | `##..` (base row only) |
| 3 | 0 | `((0,2), (0,2))` | `##..` / `##..` |

Tiles 1 and 2 are redrawn right-side up (tile 1 = upper-left + lower-right, tile 2 = left
column both rows + right column base row), and the new sentence after the diagram quotes the
measured `#...`/`.#..` and `#...`/`##..` footprints so the picture is checkable. Tiles 0
and 3 were already correct and are untouched.

#### D5 — advisories A1–A3 (optional, all trivial, all fixed)

- **A1 [42]** "The game-class cell and the probe that follows it measure …" → "The probe
  that follows the game class measures …" (cell [43] only defines the class; measured: its
  source contains no `print(`).
- **A2 [61]** "every tile is placed in the same column" → "the very first game drops all
  three of its tiles into column `0` and overflows the ceiling" (measured: first game = `3`
  placements, all column `0`, reward `-100`; over the first 100 games other columns appear).
- **A3 [68]** "Five steps back" → "Four transitions before the last — the fifth printed row"
  (measured: `rows[4]` is four transitions before the last; `rows[5]` is the next one back,
  `G=12.00`).
- A4/A5 are informational and need no notebook change.

#### Verification (verbatim)

```text
$ uv run python scripts/nb_tool.py execute 09_reasoning_rl/m09_01_rl_qlearning.ipynb \
      --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\09_reasoning_rl\m09_01_rl_qlearning.ipynb
         in 8.1s (device=cpu, timeout/cell=60s)                       [exit 0]
Debugger wall clock (Stopwatch around the call): 9.22 s

$ uv run python scripts/nb_tool.py validate 09_reasoning_rl/m09_01_rl_qlearning.ipynb \
      --require-executed
PASS 09_reasoning_rl\m09_01_rl_qlearning.ipynb (kernel=llm-reasoning-lab, code=30, cells=73)
                                                                      [exit 0]

$ uv run python scripts/nb_tool.py stats 09_reasoning_rl/m09_01_rl_qlearning.ipynb --json
{
  "total_cells": 73,
  "markdown_cells": 43,
  "code_cells": 30,
  "markdown_words": 12801,
  "avg_words_nontrivial_markdown": 297.7,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 30,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "09_reasoning_rl\\m09_01_rl_qlearning.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

Execution counts are `1…30`, **0** tracebacks, **0** error outputs. Markdown grew from
`12,487` to `12,801` words (+314 from the measured-evidence sentences, D1/D4). Every quoted
output block in the touched cells still matches executed stdout: [33] still prints
`(0.0, 20, 4)` / `(1.0, 3, 5)` / the six-row tensor, [35] `[285, 142, 27]`, [41]
`[2, 2, 4, 1]` / `length: 50`, [45] `cached tile count: 50`, [60] `-87.81` / `62.0` /
`452 of 1000`, [62] `951` / `-98.7` / `62.0`, [67] `2.7366`. Only Markdown cells were
replaced, so no code output can drift.

#### Scope / hygiene

- Writes: `09_reasoning_rl/m09_01_rl_qlearning.ipynb` (5 `replace-cell` calls, Markdown
  only), this report, and `artifacts/tmp/m09_01_rl_qlearning/` (measurement scratch,
  deleted). No code cell, `FAST_DEMO` wiring, artifact path, dependency, `src/`, `tests/`,
  `books/`, or governance file was touched; **no `git` command** was run.
- No unrelated regression: same cell/code counts (73/30), same execution counts, same
  code outputs, execution time within noise of the author's 8.5 s and QA's 8.4 s.

#### Next step

`debugging → queued` with `--bump-max-attempts 1`. The author needs no further edit; QA can
re-review the five patched cells directly (D1–D5 above give the reproduction recipe for
every number quoted in them).

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m09_01_rl_qlearning` | **PASS** | Markdown cells [0, 15, 28, 72] only (4 of 73) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | Non-blocking: the old training-loop bullet about `torch.argmax` now links to its owner lesson M1.2 §1.7 (label matches the heading); the cell-72 sentence keeps a §1.3 link for the training loop and adds §1.7 for `torch.argmax`. |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 09_reasoning_rl/m09_01_rl_qlearning.ipynb --require-executed` → PASS.
- Rewrites: 7 `part0` links rewritten into 8 owner links: `02_tensors.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb` (§1.0); `07_training_loop.ipynb` → §1.3 for the update loop and §1.7 `Softmax and cross-entropy for many classes` for `torch.argmax` (`../01_learning/m01_02_mlp_multiclass.ipynb`); labels `1.0 Tensors, computation graphs, and gradients`, `1.3 Loss, gradients, and the first learning step`, `1.7 Softmax and cross-entropy for many classes`, `torch.tensor`, `torch.argmax`.
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `torch.tensor` (owner `m01_01_neuron_classification`) reminder + link at cells 0 and 28; `torch.argmax` (owner `m01_02_mlp_multiclass`) reminder + link at cells 0, 15 and 72.
- Preservation: Pre-existing cell-0 link `Regression, batches, and training loops` → `../01_learning/m01_03_regression_batches.ipynb` and cell-72 `The math verifier` → `m09_03_math_verifier.ipynb` preserved.
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
