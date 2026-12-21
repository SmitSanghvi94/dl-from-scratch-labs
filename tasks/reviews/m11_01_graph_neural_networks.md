# QA Review — `m11_01_graph_neural_networks` (M11.1 Graph Neural Networks) — attempt 3

- **Task:** `m11_01_graph_neural_networks` · module **M11** · book `dl` · **PDF pages 506–558** (printed **476–528**)
- **Notebook:** `11_electives/m11_01_graph_neural_networks.ipynb` — 52 cells (31 Markdown / 21 code), kernel `llm-reasoning-lab`, `nbformat 4.5`, `execution_count` 1–21 contiguous
- **Task flags:** `promoted_module: null`, `test_file: null`, `requires_fast_demo: false`, `attempts: 3`, `max_attempts: 3`
- **QA reviewer:** `qa-m11-01-final2` — fresh independent reviewer. Freshness holds: `author_history[-1] = author-recheck-m11-01 ≠ qa-m11-01-final2`. Claimed `2026-12-13T01:09:08Z` (`review → in_review`).
- **Scope of this attempt:** third independent review, after the second Debugger fix (cell 37) and the author recheck. Rubric-5 is scoped to **executed-behaviour/output claims and gotchas** (blocking); prose page citations, counts and provenance wording are advisory. Re-ran the decisive attempt-2 blocker (cell 37 offset gotcha), all 6 `Watch out:` callouts, all 15 quoted output blocks, all 4 `<details>` solutions, 20+ quoted numbers, the full `FAST_DEMO = False` branch, the `set_seed` determinism claim, PDF fidelity against `dl` 506–558, originality, links, ownership and scratch.
- **Write scopes used:** refreshed notebook outputs (`nb_tool.py execute`) + this report. No notebook prose/code, `src/`, `tests/`, `books/`, `PROGRESS.md`, governance file or git operation. QA scratch lived in `artifacts/tmp/qa_m11_01_final2/` and was deleted before finishing.
- **Result:** **PASS — 10/10**. The attempt-2 blocking defect (cell 37) is genuinely fixed and now re-measured end-to-end, and every previously verified figure still reproduces on a fresh replay.

---

## 1. Measured runtime, validation, stats

| Check | Command | Result |
| :--- | :--- | :--- |
| Execution (first) | `uv run python scripts/nb_tool.py execute 11_electives/m11_01_graph_neural_networks.ipynb --device cpu --timeout 60` | `EXECUTED … in 8.7s` (device=cpu, timeout/cell=60s), exit 0; wall incl. `uv` startup **9.92 s** |
| Execution (final restore) | same command again after the full-config and replay batteries | `EXECUTED … in 9.8s`, exit 0; wall **11.04 s** |
| Validation | `uv run python scripts/nb_tool.py validate … --require-executed` | `PASS (kernel=llm-reasoning-lab, code=21, cells=52)` |
| Stats | `uv run python scripts/nb_tool.py stats … --json` | see JSON below |
| Outputs | `uv run python scripts/nb_tool.py read-outputs …` | 14 text-output cells + 1 figure (cell 46, `image/png` 37516 chars) + 2 definition-only cells (38, 42) + 4 empty starter cells (9, 19, 27, 49) = 21 code cells |
| Independent replay | fresh process, all 21 code cells `exec`'d in order, stdout diffed against stored outputs | **14/14 text-bearing cells byte-identical**, zero replay tracebacks |
| Walkthrough quotes | each fenced `text` block compared with the preceding code cell's stored stdout | **15/15 output blocks EXACT** (14 walkthrough-quoted stdout blocks + the cell-37 provenance snippet); the other fenced blocks are ASCII diagrams (cells 3, 11, 21, 29) or `<details>` expected outputs (cells 10, 20, 28, 50) |
| Solutions | all 4 `<details>` Python snippets executed verbatim | **4/4 documented outputs EXACT** (§6) |
| Determinism claim | repo-local copy with `set_seed(999)` instead of `set_seed(123)`, executed | **0 of 21 cells change any stored output** — exactly what cell 2 now claims |
| Faithful full config | repo-local copy with `FAST_DEMO = False`, `execute --timeout 300` | `EXECUTED … in 14.9s` (wall 16.13 s), exit 0, `validate --require-executed` **PASS** — the `else:` branch is complete and runnable |

Budget: **8.7 s / 9.8 s ≪ 60 s**. The `FAST_DEMO = True` default path is offline; setup cell 1 prints `torch: 2.15.0+cpu` / `device: cpu` / the `config` line.

```json
{
  "total_cells": 52,
  "markdown_cells": 31,
  "code_cells": 21,
  "markdown_words": 9007,
  "avg_words_nontrivial_markdown": 290.5,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 21,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "11_electives\\m11_01_graph_neural_networks.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

---

## 2. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` PASS; `nbformat 4.5`; 52 cells / 31 md / 21 code; `tracebacks: 0`; `error outputs: []`; `execution_count` 1–21 contiguous. |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s | **PASS** | 8.7 s (final re-run 9.8 s), exit 0. Only deliberate exception handling: cell 24 `try/except RuntimeError` around the wrong `scatter_add`, whose message is quoted verbatim in cell 25. `FAST_DEMO = False` also executes cleanly (14.9 s, validate PASS). |
| 3 | All `required_lessons`, full incremental depth, no rushed tail, no stubs, no >40-line wall | **PASS** | Headings exactly `## 11.1 Graphs as data` (3), `## 11.2 Graph convolutions` (11), `## 11.3 Message passing` (21), `## 11.4 Predicting molecular properties` (29) — verbatim `required_lessons`, in order. 842–2998 prose words per lesson; 2–9 production code cells per lesson; the tail lesson 11.4 is the deepest, not rushed. Longest code cell **34 non-comment lines** (setup cell 1), then 33 (cell 42) — under the 40-line ceiling. `stub_markers: []`. |
| 4 | `owned_gap_apis` get a toy JIT micro-lesson before use; `referenced_gap_apis` get reminder + working link | **PASS** | "graph convolution": lesson 11.2 introduces it on the 5-node toy cycle (explicit double loop, cell 12), reads it back (13), adds self-loops + normalization on the same toy graph (14–15), then packages the layer (16) — all before the model uses it (38). "message passing": lesson 11.3 builds `nn.Embedding` lookups and one message round on the 5-atom toy molecule (22), the `scatter_add` accumulation (24), both walked through (23, 25), before any model use (42, 44). `nn.Linear` reminder + link (cell 0) and `torch.zeros` reminder + link (cell 0) — both targets exist on disk and neither is re-taught. |
| 5 | Every non-starter code cell followed by an accurate walkthrough; executed-behaviour/output claims match stdout; concrete reproducing gotcha | **PASS** | 14/14 text outputs byte-identical on independent replay; **15/15** quoted output blocks exact; **6/6** `Watch out` gotchas reproduce (§4), including the previously failing **cell 37**, whose mechanism, arithmetic, diagnostic and quoted snippet output now all match measurement (§3). All 20+ quoted numbers exact (§5); cell 2's determinism claim is behavioural and reproduces (`set_seed(999)` changes nothing). Cells 38 and 42 are definition-only and cells 46/47 are a figure + its reading; every one has a walkthrough. |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + `<details>` solution | **PASS** | 11.1: 8 → 9 → 10; 11.2: 18 → 19 → 20; 11.3: 26 → 27 → 28; 11.4: 48 → 49 → 50. Exactly 4 starter cells (9, 19, 27, 49), each followed by a `<details>` solution; all 4 solutions executed verbatim — outputs exact (§6). Wrap-up cell 51 carries a fifth `<details>` of reworded book exercises. |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced LaTeX; PDF spot-check | **PASS** | Originality vs the assigned slice: **0 shared 6/8/10/12-grams**; longest shared contiguous token run **5** (`at the start of the`) — technical phrasing, not copied prose. ASCII/flow diagrams in cells 3, 11, 21, 29 (two in 29 = 5 diagrams; ≥1 per lesson). LaTeX `$`/`$$` balanced in every Markdown cell. PDF fidelity clean on 8+ concepts (§8). |
| 8 | Artifact I/O via `get_artifacts_dir()`; device via `get_device()`; `FAST_DEMO` + faithful `else:` | **PASS** | `get_artifacts_dir("fixtures/m11_01_gnn")` for both write (cell 32) and read (cell 34); fixture is an `.npz` with keys `atom_types, edge_index, edge_attr, atom_ptr, edge_ptr, y` (shapes `(576,)`, `(2,896)`, `(896,)`, `(129,)`, `(129,)`, `(128,)`). No absolute paths, no `sys.path`, no `os.chdir`, no network tokens in any code cell. `set_seed(123)` + `get_device()` printed in cell 1; five `.to(DEVICE)` calls; no `.cuda()`. Faithful `else:` (1000 molecules, 12 atoms, 28 atom types, 64 widths, 40 epochs, lr 1e-3, batch 32) executed end-to-end in **14.9 s**. |
| 9 | Strict file ownership; promoted module/test (if any); wrap-up library check | **PASS (N/A module)** | `promoted_module: null`, `test_file: null` → no module, no test, no library-check cell required; `owned_files` = this notebook only. QA refreshed outputs only. |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | `books/` mtimes 2026-12-11 19:12:21 / 19:12:22 / 2026-12-12 13:13:14 (all pre-task). Governance: `AGENTS.md` 12-12 13:22, `STYLE_GUIDE.md` 12-12 23:43, `CURRICULUM.md` 12-12 13:21, `INTERFACES.md` 12-12 22:17, `pyproject.toml`/`uv.lock` 12-12 13:22, `scripts/*` 12-12 13:21–13:34 — all predate the author window (12-13 06:35:12–06:38:16 local = 01:05:12–01:08:16 Z). Only the notebook itself and `PROGRESS.md` fall in that window, and `PROGRESS.md` carries its "Auto-generated by `scripts/task_ctl.py render-progress` — do not edit by hand" header (tool render, not a manual governance edit). **No `artifacts/tmp/m11_01_graph_neural_networks/`**; QA scratch deleted. |

---

## 3. Decisive blocker re-run — cell 37 (the attempt-2 failure), now fully reproduced

Cells 1–36 were replayed in a clean namespace and every claim in cell 37 measured off the actual tensors. All measurements below are fresh in this attempt.

| Cell 37 claim | Fresh measurement | Verdict |
| :--- | :--- | :--- |
| `A_wrong` is a square, symmetric 19×19 float tensor | `(19, 19)` `torch.float32`, `torch.equal(A_wrong, A_wrong.T) = True` | REPRODUCED |
| Molecules 1-3 have 3, 5 and 5 atoms; largest local atom number 4 | batch sizes `[6, 3, 5, 5]`; foreign edge indices min 0, max 4 | REPRODUCED |
| All 20 of their directed bonds land on atoms 0-5, inside molecule 0 | foreign directed edges = **20**; all endpoints ≤ 5 (molecule 0's slice `[0, 6)`) | REPRODUCED |
| Every one of those 20 foreign edges is soaked up by molecule 0's block | 20/20 endpoints inside `[0, 6)` | REPRODUCED |
| Atoms 6-18 keep degree 0, so 13 of the 19 atoms end isolated | `A_wrong.sum(dim=1)` = `[4,3,3,3,2,1]` + thirteen `0.0`; isolated atoms = **13 of 19** | REPRODUCED |
| `A_wrong` ends with 16 directed edges against the correct 30 | `A_wrong.sum()` = **16**, `A.sum()` = **30** | REPRODUCED |
| Eight foreign writes hit a cell empty in the correct matrix, two repeat → 6 distinct | hits on empty cells = **8**, already-set = 12, repeats among the 8 = **2**; distinct new cells = **6**; 10 (molecule 0's own) + 6 = 16 | REPRODUCED |
| The comparison reports 6 distinct entries: `(0,2)`, `(0,4)`, `(1,3)` and their three reverses | `(A_wrong>0 & A==0).sum()` = **6**: `(0,2),(0,4),(1,3),(2,0),(3,1),(4,0)` | REPRODUCED |
| Not a single entry joins two different molecules | entries with `graph_ids[src] != graph_ids[dst]` = **0** | REPRODUCED |
| Old check #1 (off-diagonal blocks of `A_wrong` all zero) passes on the buggy tensor | measured **True** — the old advice cannot detect the bug, as the cell now says | REPRODUCED |
| Old check #2 (`graph_ids[src] == graph_ids[dst]` for every carried edge) passes | measured **True** | REPRODUCED |
| Provenance assertion: both endpoints of a bond carried from molecule `m` must lie in `[offset_m, offset_m+n_m)` | snippet executed verbatim prints `True / False / False / False` for molecules 0–3, byte-identical to the quoted block; on the correct `batch["edge_index"]` it is `True` for all four molecules | REPRODUCED |
| "Training even proceeds on it" | two epochs of training with the offset-forgotten `A` rebuilt per batch: finite losses `2.7942 … 1.9140`, no exception | REPRODUCED |
| Cell 37's first fenced block equals cell 36's stdout | EXACT (byte-for-byte) | REPRODUCED |

**Stage was taught:** the cell now explains why both intuitive checks pass (the mistake rewrites bonds *inside* molecule 0's block, not across blocks) and replaces them with a provenance test that actually fails. The attempt-2 blocking defect is closed.

---

## 4. Gotcha / behavioural re-run ledger — 6 of 6 reproduce

| Cell | Claim under test | Measurement | Verdict |
| ---: | :--- | :--- | :--- |
| 5 | transposing a directed cycle is invisible: still `(5,5)` float32, row and column sums both `1.0` | reproduced: `A.T` is another 5-cycle, both sums `[1.,1.,1.,1.,1.]` | REPRODUCED |
| 7 | an incomplete (one-directional) edge list never raises; half the connectivity vanishes | reproduced: no exception; incoming `[0,1,1,1,1]` vs correct degree `[1,2,2,2,1]` (total 4 vs 8); atom 0 isolated as receiver | REPRODUCED |
| 13 | `A @ x` vs `A.T @ x` silently reverses every edge; same shape/dtype/device | reproduced: destinations `4` vs `1`; both `(5,1)` float32 cpu; `A.T` row sums still 1.0 | REPRODUCED |
| 15 | skipping normalization: `1.0 → 99.2` after ten steps, no error, step ratios `1.4`–`1.74`, normalized settles near `0.4`, shape/dtype constant | reproduced exactly: sizes `[1.0, 1.4, …, 99.2]`; ratios `1.400 … 1.736`; normalized last `0.402`; both `(5,1)` float32 | REPRODUCED |
| 15 (prose) | an isolated node's `0**-0.5 = inf` "would poison every later multiply with `nan`" | reproduced: unguarded `D@A@D` with an `inf` degree yields `[[nan, nan],[nan, 1.0]]` (a `0 * inf` product); the `inf → 0` guard removes it | REPRODUCED |
| 25 | swapping `dst` for `src` still succeeds and the per-node totals still look plausible | reproduced: `scatter_add` runs; `bincount(dst) = bincount(src) = [1,2,2,2,1]`; message mass `6.71837` both ways | REPRODUCED |
| 37 | see §3 — now reproduces in full | all 14 sub-claims match | REPRODUCED |

---

## 5. Quoted-number ledger (fresh measurement vs notebook claim) — all exact

Every value below was re-derived from an independent replay, not copied from the stored outputs.

| Cell | Notebook claim | Fresh measurement | Verdict |
| ---: | :--- | :--- | :--- |
| 1 | `torch: 2.15.0+cpu`, `device: cpu`, full `config` dict | identical | EXACT |
| 2 | determinism comes from local `Generator` seeds 0/1234 + `torch.manual_seed(123)`; `set_seed(123)` merely seeds at session start | `set_seed(999)` leaves **all 21 cells' outputs identical** | EXACT (reproduced) |
| 5 | `(5, 5)` float32, exact 5×5 cycle matrix, row sums = column sums = `[1.,1.,1.,1.,1.]` | identical | EXACT |
| 7 | `edge_index (2, 8)` int64, `8` directed pairs, degree `[1,2,2,2,1]`, symmetric `True`, atom types `[0,0,1,0,2]`, one-way incoming `[0,1,1,1,1]` | identical | EXACT |
| 11 (diagram) | A_norm row 1 weights `0.41, 0.33, 0.33` | `A_norm[1] = [0.408, 0.333, 0.333, 0, 0]` | EXACT |
| 13 | steps 1–5 walk the 1 around the cycle; `A @ x` → node **4**, explicit loop → node **1** | identical | EXACT |
| 15 | `0.0**-0.5 = inf`; unnormalized `[1.0, 1.4, …, 99.2]`; normalized last `0.402`; `A_norm` row sums `[0.9080, 1.0750, 1.0000, 1.0750, 0.9080]`; ratios `1.4`–`1.74` | identical; ratios measured `1.400 … 1.736` | EXACT |
| 17 | `features (5,4)`, `h (5,3)`, min `0.0`, rewiring differs `True` | identical | EXACT |
| 23 | `(6,4)` / `(4,4)` embeddings, `h (5,4)`, `e (8,4)`, `message_input (8,12)`, `msg (8,4)`; "12×4+4 = 52" | identical; 52 = 12·4+4 | EXACT |
| 25 | `RuntimeError: Index tensor must have the same number of dimensions as self tensor`; `summed (5,4)`; `h_new (5,4)`; `[1,2,2,2,1]`; conserved `True`; changed `True` | identical verbatim | EXACT |
| 31 | shapes `x (3,)`, `edge_index (2,4)`, `edge_attr (4,)`, `y (1,)`; target `-0.954` | identical | EXACT |
| 33 | `128` molecules, `576` atoms, `896` directed edges, range `-5.74 to 6.86`; prose `4.5 atoms/molecule`, `448` undirected bonds | identical; 576/128 = 4.5, 896/2 = 448 | EXACT |
| 35 | first six sizes `[6,3,5,5,6,4]`, directed edges `[10,4,8,8,10,6]`, `6` atom types, `96 / 32` | identical | EXACT |
| 37 | `(19, 19)`, atoms `[6,3,5,5]`, `y (4,)`, `6` comparison entries, 16 vs 30 directed edges | identical (§3) | EXACT |
| 41 | `785` trainable numbers; epochs `1.4019/1.3716`, `1.2221/1.4642`, `1.3811/1.0422`, `1.4214/1.1883`; arithmetic 96+272+272+136+9 | identical; 96+272+272+136+9 = 785 | EXACT |
| 43 | `2929` vs `785`; per MP layer `3F×F` transform + `2F×F` update | identical; 96+64+2·1312+136+9 = 2929 (784+528 = 1312 per layer) | EXACT |
| 45 | epochs `0.5016/0.6957`, `0.2884/0.4710`, `0.1765/0.2367`, `0.1222/0.2682`; baselines `1.7732 / 1.1883 / 0.2682`; "about a third", "roughly four and a half times lower" | identical; 1−1.1883/1.7732 = 0.330; 1.1883/0.2682 = 4.43 | EXACT |
| 47 | panel titles `MAE 1.19` and `MAE 0.27` | recomputed from predictions: `1.1883 → 1.19`, `0.2682 → 0.27` | EXACT |
| 50 (solution) | `0.2682` (sum) and `0.373` (mean aggregator) | identical (mean run ends `0.3730`) | EXACT |
| 51 | wrap-up `1.1883`, `0.2682`, `1.7732` | identical | EXACT |

Total: **20+ quoted numbers, all exact**, plus the 15 quoted output blocks.

---

## 6. Solutions executed verbatim (all 4)

| After starter | Documented expected output | Fresh execution | Verdict |
| :--- | :--- | :--- | :--- |
| cell 9 (6-node undirected ring) | `symmetric: True` / `degree: [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]` / `no self-loops: True` | identical | EXACT |
| cell 19 (5-node star) | `raw: [4.0, 1.0, 1.0, 1.0, 1.0]` / `normalized: [1.465, 0.816, 0.816, 0.816, 0.816]` | identical | EXACT |
| cell 27 (one message round module) | `summed shape: (5, 4)` / `messages conserved: True` | identical | EXACT |
| cell 49 (mean vs sum aggregator) | `sum aggregator , validation MAE: 0.2682` / `mean aggregator, validation MAE: 0.373` | identical (the block is documented as "the last two lines of the run"; four epoch logs precede them) | EXACT |

Solution code only uses names defined by earlier cells, so all four are runnable by the reader in order.

---

## 7. Lesson coverage and depth floors

All four `required_lessons` strings are present verbatim as `##` headings, in order: `11.1 Graphs as data` (cell 3), `11.2 Graph convolutions` (11), `11.3 Message passing` (21), `11.4 Predicting molecular properties` (29). Header (cell 0): title `11.1 — Graph Neural Networks`, `**Module:** M11 · Electives | **Source:** DL crash course (dl)`, printed/PDF page line, 3 prerequisites, 4-item lesson list, new-feature table, previously-learned list and the offline-fixture note. Module M11 is correct — **no module mismatch**. Header page line is `**Printed pages:** 476–528 · **PDF pages:** 506–558`, exactly the manifest range (footers verified: PDF 506 = `476 Chapter 11`, PDF 558 = `528 Chapter 11`).

Prose word counts exclude fenced blocks, inline code, LaTeX and HTML tags.

| Lesson | cells | prose words | code cells (prod. + starter) | `Watch out` | `<details>` | starter | ASCII diagram |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :---: |
| 11.1 Graphs as data | 3–10 | 842 | 2 + 1 (cell 9) | 2 (5, 7) | 1 (10) | 9 | 1 (cell 3) |
| 11.2 Graph convolutions | 11–20 | 1202 | 3 + 1 (cell 19) | 2 (13, 15) | 1 (20) | 19 | 1 (cell 11) |
| 11.3 Message passing | 21–28 | 975 | 2 + 1 (cell 27) | 1 (25) | 1 (28) | 27 | 1 (cell 21) |
| 11.4 Predicting molecular properties | 29–50 | 2998 | 9 + 1 (cell 49) | 1 (37) | 1 (50) | 49 | 2 (cell 29) |
| Wrap-up | 51 | 380 | 0 | 0 | 1 (exercises) | – | 0 |

Totals: **≥ 6397 prose words** (floor 1600 for 4 lessons), **5 ASCII diagrams** (floor 3; ≥1 per lesson), **6 `Watch out` callouts** (floor 1/lesson), **5 `<details>`** (4 lesson solutions + wrap-up exercises), **exactly 4 starter cells** (`9, 19, 27, 49`), **no stub markers**, **no >40-line code wall** (max 34 non-comment lines), LaTeX balanced, 6/6 unique relative links resolve on disk.

---

## 8. PDF fidelity and originality (`dl`, PDF pages 506–558 = printed 476–528)

**Concepts spot-checked against the extracted slice** (footer markers confirmed on the pages cited): `ZINC` / `torch_geometric` as the real-graph data source — PDF 513–516; logP as the "water-octanol partition coefficient" — PDF 513–515; `self-loops` described as lying on the adjacency matrix's diagonal and symmetric normalization as multiplying the degree matrix with reciprocal square roots on both sides — PDF 511–512; transform → propagate → update decomposition — PDF 510–512; `edge_index` usage with `to_dense_adj` and block-diagonal batching — PDF 518–520 (also 514); 28 atom types — PDF 515; GCN test "an MAE of around 0.46" — PDF 521; message-passing network "an MAE of around 0.22. This result significantly improves that of the graph convolutional network" — PDF 526. The notebook's reported ordering (GCN `1.1883` vs MPN `0.2682`) matches the book's 0.46 → 0.22 direction; magnitudes differ because the fixture is a synthetic offline stand-in, which the notebook states explicitly.

**Originality:** notebook Markdown prose (**7032 tokens**; fenced code / inline code / LaTeX / HTML removed) vs the assigned slice (**18170 tokens**): **0 shared 6-grams, 0 shared 8-grams, 0 shared 10-grams, 0 shared 12-grams; longest shared contiguous token run = 5** (`at the start of the`) — technical phrasing, not copied prose. Five ASCII diagrams; LaTeX delimiters balanced in every Markdown cell.

---

## 9. Offline, device, links, ownership, scratch

- **Offline:** zero `urllib` / `requests` / `http(s)` / `hf_hub` / `huggingface` / `socket` / `download` / `wget` / `open(` tokens in any code cell. The fixture is synthesised deterministically (`torch.Generator().manual_seed(1234)`, first example `manual_seed(0)`) and stored as `molecules.npz` under `get_artifacts_dir("fixtures/m11_01_gnn")` with the real graph-dataset keys `atom_types, edge_index, edge_attr, atom_ptr, edge_ptr, y` (30 194 bytes; 128 molecules / 576 atoms / 896 directed edges — restored to the fast configuration by the final execute). The `else:` branch's ZINC download appears only in prose/`else`, never executed in fast mode.
- **Device:** `set_seed(123)` before any tensor; `DEVICE = get_device()` printed as `cpu`; `torch.manual_seed(123)` in cells 16, 40, 44 and the solution; five `.to(DEVICE)` calls; no `.cuda()`.
- **Links:** 6/6 unique relative links resolve (`../03_vision/m03_02_cnn_classification.ipynb`, `../part0_pytorch_foundations/05_neural_networks.ipynb`, `../01_learning/m01_03_regression_batches.ipynb`, `../part0_pytorch_foundations/02_tensors.ipynb`, `../part0_pytorch_foundations/07_training_loop.ipynb`, `m11_02_active_reservoir.ipynb`).
- **Ownership:** only `owned_files` = the notebook was refreshed (`nb_tool.py execute`) plus this report. No `books/`, governance, `scripts/`, `src/` or `tests/` change is attributable to this task's author window; the `src/from_scratch_lib/book1/generate.py`, `book2/*.py` and their tests touched at 06:11–06:41 belong to other tasks' promoted-module work (this task promotes nothing). No git commands used.
- **Books:** mtimes 2026-12-11 19:12:21 / 19:12:22 / 2026-12-12 13:13:14 — untouched.
- **Scratch:** no `artifacts/tmp/m11_01_graph_neural_networks/`; QA's own `artifacts/tmp/qa_m11_01_final2/` (replay scripts, full-config and `set_seed(999)` copies, PDF extract) was deleted after use. The temporary full-config run left the shared fixture at 1000 molecules; it was restored to the fast configuration (128 molecules / 576 atoms) by a final `nb_tool.py execute` of the real notebook (9.8 s), and `validate --require-executed` re-passed afterwards.

---

## 10. Non-blocking advisories (not part of the verdict)

1. **Header page range covers the whole assigned slice, not just the taught sections.** Header says printed 476–528 / PDF 506–558 (matches the manifest), while the lessons cover printed 476–496 (PDF 506–526); Projects 11A/11B (printed 497–528) are not covered by any M11 notebook (`m11_02` begins elsewhere). Provenance/coverage note for the Orchestrator only.
2. **Cell 37 uses an inline paraphrase for one printed line.** It says "for example `molecule 1: bonds escaped its atom block`", while the snippet actually prints `molecule 1: bonds inside its own atom block = False`. The behaviour and the fenced output block immediately below are exact; only the inline wording differs from the literal label. Cosmetic.
3. **Cell 25's suggested sanity print cannot detect the swap it warns about.** `torch.bincount(dst)` equals `torch.bincount(src)` on the bidirectional edge list (measured `[1,2,2,2,1]` both ways), so that particular print passes after the mistake — though the callout itself already says the totals "still look perfectly reasonable". Advisory since no executed-output claim is contradicted.
4. **Cell 29's ASCII `graph_ids: 0 0 0 1 1 2 2 2 2 3 3`** is a hypothetical four-molecule batch, not the fixture's actual `[6,3,5,5]`; it is illustrative only but could be labelled as such.
5. **`PROGRESS.md` mtime falls inside the author-recheck window** but carries the auto-generated `render-progress` header — a sanctioned tool render, not a manual governance edit.

None of items 1–5 contradicts executed stdout.

---

## VERDICT: PASS

- **10-point rubric:** **10 PASS / 0 FAIL.** The attempt-2 blocking defect in **cell 37** is fixed and independently re-measured: all 20 foreign offset-forgotten bonds land inside molecule 0's block (0 cross-molecule entries), `A_wrong.sum(dim=1)` is `[4,3,3,3,2,1]` + 13 zeros (13/19 atoms isolated), the comparison reports exactly `(0,2)`, `(0,4)`, `(1,3)` + reverses (6 entries, 16 vs 30 directed edges), both previously recommended checks still pass on the buggy tensor (as the cell now states), the replacement provenance assertion prints `True/False/False/False` byte-identical to its quoted block and `True×4` on the correct edge index, and training proceeds unchanged.
- **Measured runtime:** **8.7 s** (final re-run **9.8 s**) with `nb_tool execute --device cpu --timeout 60`, 0 tracebacks; faithful `FAST_DEMO = False` branch runs clean in **14.9 s** and validates.
- **Evidence base:** 14/14 text outputs byte-identical on independent replay; 15/15 quoted output blocks exact; 20+ quoted-number checks all exact; **6/6 gotcha callouts reproduce**; 4/4 solutions exact; 4/4 required lessons verbatim; 6/6 links resolve; PDF fidelity on 8+ concepts; originality clean (0 shared 6/8/10/12-grams, longest shared run 5 tokens); `set_seed(999)` changes no output; ownership / scratch / offline / device audits clean.
- **Transition:** `in_review → ready_to_integrate`, review duration **452 s**, report `tasks/reviews/m11_01_graph_neural_networks.md`.

---

## Appendix — prior fix record (attempt 2 Debugger, retained verbatim for the audit trail)

## Debugger root-cause fix

- **Agent:** `dbg-m11-01-1`. **Claim:** `blocked → debugging` at `2026-12-13T01:01:06Z` (`uv run python scripts/task_ctl.py claim --role debugger --agent dbg-m11-01-1 --task-id m11_01_graph_neural_networks --json`). **Classification:** Case A — local, fixable prose/claim bug inside `owned_files`, no governance or shared-contract change.
- **Scope written:** cell 37 of `11_electives/m11_01_graph_neural_networks.ipynb` via `nb_tool.py replace-cell --index 37 --from-file`, plus this report. Code cell 36 was **not** modified; `FAST_DEMO`, the `else:` branch, the fixture, dependencies, `books/` and governance files were not touched. No git commands. Scratch lived in `artifacts/tmp/m11_01_graph_neural_networks/` and `artifacts/tmp/` and was deleted before finishing.

### Root cause

The cell 37 `Watch out` was written from the *expected* failure of forgetting batch offsets, not from the measured one. Two independent errors followed:

1. **Wrong mechanism.** The text said the bug makes molecules bond to *each other* ("a chimera in which molecule 2's atoms are chemically bonded to molecule 1's"; "molecule 1's bonds now land on molecule 0's atoms, molecule 2's bonds land on the first two molecules' atoms"). Measured, molecules 1–3 have only 3–5 atoms each, so their local atom numbers `0…4` are reused as global numbers and every foreign bond lands **inside molecule 0's own six-atom block**. No bond crosses a molecule boundary at all.
2. **Wrong diagnostic.** It recommended asserting that the off-diagonal blocks of `A` are zero, "or equivalently every `graph_ids[edge_source]` must equal `graph_ids[edge_target]`". Both assertions are **True on the very `A_wrong` the cell builds**, so a reader following the advice detects nothing. The block test only catches bonds that leave the batch's block structure; the `graph_ids` comparison only proves the two endpoints agree with each other, not that they belong to the molecule whose bond list produced the edge.

### Measured evidence (cell 36's own batch: `train_graphs[:4]`, sizes `[6, 3, 5, 5]`)

Cells 1–36 were replayed in a clean namespace and the following were read off the actual tensors:

| Quantity | Measured value |
| :--- | :--- |
| `A_wrong` | `(19, 19)` `float32`, `torch.equal(A_wrong, A_wrong.T) = True` |
| atom starts / edge counts per molecule | `[0, 6, 9, 14]` / `[10, 4, 8, 8]` |
| foreign directed edges written by molecules 1–3 | **20**, all with endpoints in `0–5` (molecule 0's slice) — molecule 1 uses local atoms `0–2`, molecules 2 and 3 use `0–4` |
| foreign writes that hit a cell empty in `A` | **8** (per molecule `0, 2, 2, 4`); two of them repeat an already-set cell, so **6 distinct** bogus cells |
| bogus cells (`A_wrong > 0 & A == 0`) | `(0,2), (0,4), (1,3)` + reverses; every endpoint has `graph_ids = 0`; **0** cells join different molecules |
| `A_wrong.sum(dim=1)` | `[4.0, 3.0, 3.0, 3.0, 2.0, 1.0]` then thirteen zeros — atoms **6–18 isolated** (13/19) |
| total directed edges | `A_wrong` **16** vs correct `A` **30** |
| recommended check #1: off-block entries | `A_wrong` = **0** (passes), `A` = 0 |
| recommended check #2: `graph_ids[src] == graph_ids[dst]` per carried edge | **True** on the buggy build (passes) |
| provenance/slice check `offset_m <= e < offset_m + n_m` per molecule | molecule 0 **True**; molecules 1, 2, 3 **False** (e.g. molecule 1's local atoms `0–2` lie outside `[6, 9)`) |
| same slice check on correct `batch["edge_index"]` | **True** for all four molecules |

### Fix

- Cell 37 Markdown rewritten (only cell changed). It now states the measured mechanism — the 20 foreign bonds land inside molecule 0's block, atoms 6–18 keep degree 0, `A_wrong.sum(dim=1)` is `[4,3,3,3,2,1]` + 13 zeros, 8 foreign writes / 6 distinct differing cells, 16 vs 30 directed edges — and explains why the printed label "bonds that would join two different molecules" is a symptom expectation, not what the comparison actually counts (measured: not one entry joins two molecules).
- The `Watch out` callout now says explicitly that forgetting the offset never raises, that `A_wrong` stays square/symmetric and training proceeds, and that **both** previously recommended checks pass on the buggy tensor and therefore cannot catch this mistake. It replaces them with a provenance assertion: every edge carried from molecule `m` must place both endpoints inside `m`'s own atom slice `[offset_m, offset_m + n_m)`.
- A fenced Python snippet (using only names already defined in cell 36) implements the slice check against `edges_local`, followed by its executed output: molecules 0/1/2/3 → `True/False/False/False`.
- The quoted output block at the top of cell 37 is unchanged and still byte-identical to cell 36's stdout (verified programmatically), because the code cell was not touched.
- The snippet was re-executed verbatim in the cells-1–36 namespace: captured stdout equals the quoted block exactly (`molecule 0 … = True`, molecules 1–3 `= False`).

### Verification after the fix

| Check | Result |
| :--- | :--- |
| `nb_tool.py execute … --device cpu --timeout 60` | `EXECUTED … in 8.3s`, exit 0 (first post-patch run 8.6 s) |
| `nb_tool.py validate … --require-executed` | `PASS (kernel=llm-reasoning-lab, code=21, cells=52)` |
| `nb_tool.py stats … --json` | see JSON below |
| `nb_tool.py read-outputs` | all 21 code cells unchanged; cell 36 output byte-identical to the quoted block; `tracebacks: 0`; `execution_count` 1–21 |
| quoted-output audit | every fenced `text` block matches its preceding code cell's stored stdout; the only exceptions are the 4 `<details>` solution outputs (cells 10, 20, 28, 50), which follow empty starter cells by design; cell 37's first block equals cell 36's stdout and its second block equals the snippet's fresh stdout |
| unrelated regression | none observed: outputs of cells 1–50 match the ledger in §4 of this report; `FAST_DEMO`, the `else:` branch, fixture, imports and file links untouched |

```json
{
  "total_cells": 52,
  "markdown_cells": 31,
  "code_cells": 21,
  "markdown_words": 9007,
  "avg_words_nontrivial_markdown": 290.5,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 21,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "11_electives\\m11_01_graph_neural_networks.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

**Status:** transition `debugging → queued` with `--bump-max-attempts 1`; the cell 37 blocking defect is fixed and re-measured, and a fresh author/QA pass can re-check it.

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m11_01_graph_neural_networks` | **PASS** | Markdown cell [0] only (1 of 52) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | None blocking |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 11_electives/m11_01_graph_neural_networks.ipynb --require-executed` → PASS.
- Rewrites: 4 `part0` links rewritten into 5 owner links: `05_neural_networks.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb` (§1.3 for `nn.Linear`) and `../01_learning/m01_02_mlp_multiclass.ipynb` (§1.5 for `nn.Sequential`); `02_tensors.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb` (§1.0 for `torch.zeros`); `07_training_loop.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb` (§1.3); labels `1.3 Loss, gradients, and the first learning step`, `1.5 Stacking neurons into a multilayer perceptron`, `nn.Linear`, `torch.zeros`.
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `nn.Linear` and `torch.zeros` (owner `m01_01_neuron_classification`) reminders + owner links at cell 0.
- Preservation: Pre-existing cell-0 `Regression with mini-batches` → `../01_learning/m01_03_regression_batches.ipynb`, `CNN classification` → `../03_vision/m03_02_cnn_classification.ipynb`, and cell-51 `Active learning and reservoir computing` → `m11_02_active_reservoir.ipynb` preserved.
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
