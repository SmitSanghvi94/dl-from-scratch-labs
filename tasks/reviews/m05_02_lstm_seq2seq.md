# QA Review — `m05_02_lstm_seq2seq` (M5.2 LSTM Gates and Sequence-to-Sequence Models)

- **Task:** `m05_02_lstm_seq2seq` · module **M5** · book `dl` · **PDF pages 329–354** (printed **299–324**)
- **Notebook:** `05_sequences/m05_02_lstm_seq2seq.ipynb` — **89 cells (58 Markdown / 31 code)**, kernel `llm-reasoning-lab`
- **Task flags:** `promoted_module: null`, `test_file: null`, `requires_fast_demo: false`, `attempts: 2`, `max_attempts: 2`
- **QA reviewer:** `qa-wf13-m05_02_lstm_seq2seq` — did not author this notebook. Freshness: `author_history[-1] = author-wf13-m05_02_lstm_seq2seq` ≠ reviewer id. Claimed `2026-12-12T18:46:21Z` (`review → in_review`).
- **Scope:** all 10 rubric points; full independent replay of all 31 code cells with byte-diff against stored stdout; every quoted output block in walkthroughs cross-checked; all **26 `> **Watch out:**` callouts** re-tested from the replayed namespace; all **4 lesson `<details>` solutions executed verbatim**; PDF 329–354 re-read for fidelity and originality; ownership / scratch / offline / device / link / duplicate audits.
- **Write scopes used:** refreshed notebook outputs (`nb_tool.py execute`) + this report only. No notebook prose/code, `src/`, `tests/`, `books/`, `PROGRESS.md`, governance, or git operations.
- **Result:** **PASS — 10/10.** This is the second QA attempt (`attempts 2/2`); every blocking item from the wave-12 review is fixed and measured.

---

## 1. Measured runtime, validation, stats

| Check | Command | Result |
| :--- | :--- | :--- |
| Execution | `uv run python scripts/nb_tool.py execute 05_sequences/m05_02_lstm_seq2seq.ipynb --device cpu --timeout 60` | `EXECUTED … in 8.1s (device=cpu, timeout/cell=60s)`, exit 0; wall clock incl. `uv` startup **9.18 s** |
| Validation | `uv run python scripts/nb_tool.py validate … --require-executed` | `PASS 05_sequences\m05_02_lstm_seq2seq.ipynb (kernel=llm-reasoning-lab, code=31, cells=89)` |
| Stats | `uv run python scripts/nb_tool.py stats … --json` | JSON below |
| Outputs | `uv run python scripts/nb_tool.py read-outputs … --max-chars 6000` | 27 non-starter code cells all carry stored stdout; **0 tracebacks**; 4 starter cells unexecuted by contract |
| Independent replay | fresh process, all 31 code cells `exec`'d in order, stdout diffed against every stored output | **0 mismatches, 0 tracebacks** — every printed value reproduces exactly |
| Solutions | 4 `<details>` snippets executed verbatim (cells 16, 39, 65, 87) | **4/4 exact match** with their “Expected output” blocks |
| Output-block cross-check | 26 walkthrough ```text blocks matched against stored stdout | **26/26 present verbatim** |

Budget: **8.1 s ≪ 60 s**; task does not require fast demo, and the notebook still defaults to `FAST_DEMO = True`. `LLM_LAB_DEVICE=cpu` honoured; setup cell 1 prints `torch: 2.15.0+cpu` / `device: cpu`.

```json
{
  "total_cells": 89,
  "markdown_cells": 58,
  "code_cells": 31,
  "markdown_words": 13036,
  "avg_words_nontrivial_markdown": 224.8,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 31,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "05_sequences\\m05_02_lstm_seq2seq.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

### Depth floors (`STYLE_GUIDE.md` §5), measured per lesson

| Lesson | cells | Markdown words | non-starter code cells | `Watch out` | `<details>` | starter | ASCII diagram |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :---: |
| 5.5 Vanishing/exploding gradients (cell 2) | 2–16 | 1843 | 4 (3, 6, 9, 12) | 4 | 1 | cell 15 | 1 (cell 2) |
| 5.6 LSTM and GRU gates (cell 17) | 17–39 | 3065 | 8 (18, 21, 23, 26, 28, 30, 33, 35) | 7 | 1 | cell 38 | 2 (cells 17, 32) |
| 5.7 Sequence-to-sequence translation (cell 40) | 40–65 | 4243 | 8 (41, 44, 47, 50, 53, 56, 59, 61) | 8 | 1 | cell 64 | 1 (cell 40) |
| 5.8 Teacher forcing and decoding (cell 66) | 66–87 | 2977 | 6 (68, 71, 74, 77, 80, 83) | 6 | 1 | cell 86 | 1 (cell 66) |
| Wrap-up | 88 | 491 | 0 | 0 | 1 (book exercises) | – | 0 |

Totals: **13 036 Markdown words** (floor 2000 for 4 lessons), **5 ASCII diagrams** (floor 3, ≥1 per lesson), **26 `Watch out` callouts**, **5 `<details>`** (4 lesson solutions + wrap-up exercises), **exactly 4 starter cells** (one per lesson), **0 stub markers**, **0 duplicate Markdown cells** (exact or first-200-char near-duplicate), **0 unexecuted non-starter code cells**. Longest code cell: **cell 77 = 37 non-blank lines** (under the 40-line hard ceiling). All four required lesson headings present and verbatim: cells **2, 17, 40, 66**.

---

## 2. Rubric — 10 rows

| # | Check | Result | Cell-indexed evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed`: `PASS (kernel=llm-reasoning-lab, code=31, cells=89)`. Stats and read-outputs parse cleanly; 31 code cells, 0 tracebacks. |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s | **PASS** | **8.1 s** (wall 9.18 s), exit 0, `tracebacks: 0`. `LLM_LAB_DEVICE=cpu` honoured; cell 1 prints `torch: 2.15.0+cpu`, `device: cpu`. Independent replay of all 31 cells reproduced every stored stdout character-for-character. |
| 3 | All `required_lessons` present with incremental depth; no rushed tail, stubs, or >40-line walls | **PASS** | Lessons at cells 2/17/40/66 = the four manifest titles verbatim. 4/8/8/6 non-starter code cycles; 1843/3065/4243/2977 words; 1/2/1/1 ASCII diagrams. Stub markers: none. Longest code cell 77 = 37 lines (< 40 ceiling). |
| 4 | `owned_gap_apis` toy micro-lesson before first production use; `referenced_gap_apis` reminder + working link | **PASS** | `nn.LSTM`: md 17 → toy code **18** `(2,5,4)→(2,5,6)` → walkthrough 19, before first production use in 21. `nn.GRU`: md 32 → toy code **33** → walkthrough 34, before 35. **Teacher forcing: md 58 → toy-integer feeding demo 59 → walkthrough 60, immediately before the first production use in `Seq2Seq.teacher_forced_logits` (cell 61)** — the wave-12 ordering defect is fixed. Referenced `nn.RNN` (cells 0, 8) and `nn.Embedding` (cells 0, 52) both have one-line reminders + links that resolve on disk. |
| 5 | Walkthroughs accurate, cited shapes/numbers match stdout, concrete reproducible gotcha | **PASS** | Full replay diff: **0 mismatches over 31 code cells**; 26/26 ```text output blocks present verbatim in stored stdout; 4/4 solution outputs reproduce exactly; 26 `Watch out` claims re-run and all reproduce (ledger §4). All eleven wave-12 mismatches are fixed and now measured in-code: cells 4, 22, 28/29, 30/31, 33/35, 41/44, 62, 68/69, 80/81. |
| 6 | Every lesson ends Key Takeaway + Micro-Exercise + starter + `<details>` solution | **PASS** | 5.5: 14 (takeaway+try) / 15 starter / 16 solution; 5.6: 37 / 38 / 39; 5.7: 63 / 64 / 65; 5.8: 85 / 86 / 87. 4 takeaways, 4 “Try it yourself”, 4 starter stubs, 5 `<details>`. |
| 7 | Original prose, ASCII diagrams on flow changes, balanced renderable LaTeX | **PASS** | Whitespace/punctuation-invariant comparison vs PDF 329–354: **0 shared 30-char and 0 shared 40-char substrings** (notebook 56 352 normalised chars vs book 47 414); longest common run 27 chars (`boththeencoderandthedecoder`). 5 aligned ASCII diagrams at shape/flow changes (cells 2, 17, 32, 40, 66). Every `$`/`$$` balanced; no `\text`, `\begin`, `\end`. |
| 8 | Artifact I/O via `get_artifacts_dir()`, device via `get_device()`, `FAST_DEMO` + faithful `else:` | **PASS** | Cell 1: `set_seed(123)`, `DEVICE = get_device()`, prints `torch:`/`device:`, `FAST_DEMO = True` with the full-book config in `else:` (`embed_dim 300 / hidden_size 128 / batch 256 / 25 epochs / teacher_prob 0.85 / max_tokens 10 / frame_width 12` — all four values confirmed against PDF pp.338, 339, 348, 349). Only `get_artifacts_dir()` is used for I/O (cell 41). The `else:` path is now executable in principle: the corpus reader keeps the book's length filter (cell 44, `len ≤ MAX_TOKENS` both sides, PDF p.337), `FRAME_WIDTH >= MAX_TOKENS + 2` is asserted **before** padding (cell 50), and full mode's 12 = `sos + 10 words + eos` matches the book's `pad()` arithmetic (p.336, measured). No absolute paths, no `sys.path`, no `os.chdir`, no `.cuda()`. |
| 9 | Strict file ownership; promoted module/test match `INTERFACES.md`, ruff + pytest, inline match | **PASS** | `promoted_module/test_file = null` → no module/test obligations; `INTERFACES.md` (“M1-M5 … promote nothing”) lists no M5 module, and no file under `src/`/`tests/` references the task. Only `05_sequences/m05_02_lstm_seq2seq.ipynb` was written by the author; the only other write is QA's `nb_tool.py execute` output refresh. |
| 10 | `./books/` and governance untouched; `artifacts/tmp/<task>/` cleaned | **PASS** | `books/` newest entry 12-12 13:13 (setup, before the author window); `AGENTS.md` 13:22, `CURRICULUM.md` 13:21, `scripts/` 16:53, `.agents/roles/` 11-12, `src/from_scratch_lib/common.py` + `tests/test_common.py` 11-12, `pyproject.toml`/`uv.lock` 13:22 → untouched. `INTERFACES.md` 22:17, `PROGRESS.md` 23:37, `STYLE_GUIDE.md` 23:43:50 predate the author claim (23:44:40 local) and are Orchestrator/Integrator writes. `artifacts/tmp/` exists and is **empty**; the single task artefact is the 2756 B corpus fixture under `artifacts/fixtures/m05_02_seq2seq/`, owned by `get_artifacts_dir()`. |

---

## 3. Wave-12 blocking fixes — all verified

| Wave-12 item | Now (measured on this host, torch 2.15.0+cpu) | Verdict |
| :--- | :--- | :--- |
| Old cell 26: “biases set to zero” | Cells **28/29** measure it: forget slice `-0.2475 … 0.2155`, sigmoid `0.4384 … 0.5537`, `all biases exactly zero: False`; prose states `uniform(-1/√H, 1/√H)`, bound `0.25` | fixed |
| Old cell 66: `ignore_index` default `0` | Cell **68** prints `default ignore_index: -100` from `inspect.signature`; cell **69** explains it | fixed |
| Old cell 78: “five `2`s after it” | Cell **81**: “the four `2`s after it (five `2`s in total, because the row has eight entries)” — row `[6,7,12,2,2,2,2,2]` | fixed |
| Old cell 42: “third pair” | Cell **45**: “the **fourth** corpus pair” for printed `in_sentences[3]` | fixed |
| Old cell 4: unmeasured “four orders” | Cell **3** now tabulates `0.9/1.0/1.05/1.2/10.0` and cell **4** only quotes its own stdout; no last-token claim | fixed |
| Old cells 22/33: ULP off by 2× | Cells **21/35** measure the ladder with `torch.nextafter` (`[0.5,1)→2^-24`, `[1,2)→2^-23`, `[2,4)→2^-22`); walkthroughs use those measured values | fixed |
| Old cell 28: “10^5 per unit” | Cell **30** prints both steps (`5.403e+07`, `5.400e+02`); cell **31** says “one constant factor per unit” is the wrong model | fixed |
| Old cell 22: constant-shift symptom | Cells **23/24**: `single-bias max change 0.32683423161506653`, `last-step change range [0.0017, 0.2949]`, `allclose to nn.LSTM: False`; prose says state-dependent | fixed |
| Old cell 45: “compares indices `<` special count” | Phrase removed (grep: 0 hits); cell **46** keeps only true ordering arguments | fixed |
| Old cell 57: “different seed would see a mix” | Cell **61** prints seeds 1–8 `[6,6,6,6,4,5,6,5]`; cell **62** explains `0.85**6 = 0.377` | fixed |
| Rubric 4: teacher-forcing toy demo after first use | Now cells **58→59→60**, immediately before `Seq2Seq.teacher_forced_logits` (cell 61) | fixed |
| Rubric 8: `else:` frame width 10 could not stack | Full mode is `frame_width 12`, reader keeps the book's `len ≤ max_length` filter (cell 44), `FRAME_WIDTH >= MAX_TOKENS + 2` asserted before padding (cell 50) | fixed |

---

## 4. Cross-checked numbers (≥8) — quoted vs executed

Every value below was matched against `read-outputs` stdout **and** the independent replay; both were identical.

| Cell (walkthrough) | Quote | Executed value | Match |
| ---: | :--- | :--- | :--- |
| 4 | `float32 largest normal: 3.4028234663852886e+38`; `0.9→1.4781e-02`, `1.05→7.0400e+00`, `1.2→1.4698e+03`, `10.0→inf` / `1.0000e+40` | same | ✔ |
| 2 | `0.9**40 ≈ 0.0148`, `1.2**40 ≈ 1469.8` | 0.01478…, 1469.77… | ✔ |
| 7 | `3.634e-40`, `1.541e-44`, `0.000e+00`; float64 `1.148e-54`; ratio `1.830e-39` | same | ✔ |
| 10 | `2.629084e-25`, `-1.437177e-01`, `ratio 1.829e-24`, `allclose to zero: True`, `[-0.5999, 0.2952]`; default `atol=1e-8` | same; `torch.allclose` doc: `rtol=1e-05, atol=1e-08` | ✔ |
| 13 | `54.8815` → `1.0000`; tiny `3.000e-25` unchanged; factor `1.0/54.8815`; clip-before-`backward()` → norm `0.0`, `.grad is None`, no error | same; gotcha re-run returned `0.0` with all grads `None` | ✔ |
| 19 | `(2,5,6)` / `(1,2,6)` / `(5,2,6)`; `0.2093123197555542`; `batch_first` default `False` | same; `nn.RNN/LSTM/GRU(2,2).batch_first is False` | ✔ |
| 22/24 | `5.960464477539063e-08`; `[0.5,1)` step `5.960464477539063e-08`, `[1,2)` `1.1920928955078125e-07`; single-bias `0.32683423161506653`, `[0.0017, 0.2949]` | same; merged-linear alternative also reproduces at `5.960e-08` | ✔ |
| 27 | gates `0.2173–0.7646`, `0.3007–0.8502`, `0.1751–0.7862`, candidate `-0.8930…0.8377` | same | ✔ |
| 29/31 | forget slice `-0.2475/0.2155`, sigmoid `0.4384/0.5537`, `all biases exactly zero: False`; gradients `3.5125e-15 / 1.8977e-07 / 1.0247e-04`; factors `5.403e+07 / 5.400e+02`; gates `[0.5, 0.7311, 0.8808]` | same | ✔ |
| 34/36 | `[-0.5693, 0.5278]`; `not enough values to unpack (expected 3, got 2)`; `1.1920928955078125e-07`; `[1,2)` `1.1920928955078125e-07`, `[2,4)` `2.384185791015625e-07` | same; fused-GRU mistake measured `0.220965` difference | ✔ |
| 42/45 | `sentence pairs written: 40`; `bytes: 2756`; `tab-separated fields: 3`; `pájaro` 6 vs 7; `sentence pairs: 40`, cap 5; longest 5/4; fourth pair `['i','see','the','blue','cat'] → ['veo','el','gato','azul']` | same; fixture on disk 2756 B; tokenizer drops digits/quotes/dashes/`¿` as claimed | ✔ |
| 48/51 | vocab `{'<pad>':0 … 'the':15}` / `(15)`; `encode: [15,12,7]`; `longest encoded: 7`; frame 8; batch `(16,8)`; first target `[1,13,6,7,12,2,0,0]` | same; every frame pads to exactly 8 | ✔ |
| 54 | `(16,8,32)`; `(1,16,48)`; `pad row magnitude: 0.0`; `cut length: 5`; `context difference: 0.46324923634529114` | same | ✔ |
| 57 | `(16,15)`; `(1,16,48)`; rows sum to one; greedy ids all `1`; `Linear` on `(16,1,48)` → `(16,1,15)` | same; re-measured `(4,1,15)` shape | ✔ |
| 60/62 | schedules `[1,5,6,7,9]`, `[1,9,6,9,9]`, `[1,9,9,9,9]`; `(16,7,15)`; `6 6 0`; change `0.516754686832428`; seeds 1–8 `[6,6,6,6,4,5,6,5]`; `0.85**6 = 0.377` | same; coin draws re-run `0.8303 / 0.1261 / 0.9075` | ✔ |
| 69 | `masked NLL 2.083772897720337` == `cross_entropy(ignore_index=0)`; `default ignore_index: -100` | same | ✔ |
| 72/75 | `2.5292 … 0.0537`; `1.0273`@4; `0.6883`@8; `2.5309 … 0.0222`; `0.6801`@10 | same; `ln(15)=2.708` | ✔ |
| 78/81/84/88 | `180/180 = 1.0000` both modes; `158/180 = 0.8778` (22 lost); `raw greedy ids [6,7,12,2,2,2,2,2]`; early model `'el pájaro azul'`; `encoded [15,3,7]`; `0.0222` vs `0.0537`; LSTM `5.96e-08` / GRU `1.19e-07` | same; token accounting re-measured `180` and `4.5` tokens/sentence; `loader.generator.manual_seed(7)` replays the first permutation exactly | ✔ |

**Gotcha ledger — all 26 `Watch out:` callouts re-run:** reproduced ✔ = 4 (`inf` through `backward`, no exception), 7 (float32 underflow vs float64 `1.148e-54`), 10 (`allclose` default `atol=1e-8` makes vanishing gradients look clean), 13 (clip before `backward` → norm `0.0`, `.grad is None`, silent), 19 (`batch_first=False` default; transposed call reinterprets axes), 22 (missing `bias_hh_l0` → `allclose False` while shapes pass), 24 (structure checks pass, value check fails), 27 (untrained gate ranges), 29/31 (forget-bias dial; `manual_seed` inside helper), 34 (exact two-vs-three unpack error), 42 (UTF-8 write/read), 45 (regex silently drops chars — measured), 48 (`KeyError` vs `.get`→`3`), 51 (`<sos>` never predicted; target shift), 54 (zero-embedding pad still moves the GRU state), 57 (`nn.Linear` swallows a 3-D input), 60/62 (one coin per step for the whole batch; `8-1=7`), 69 (`ignore_index` must be bound to `PAD`), 72 (`zero_grad` accumulation), 75 (sampler generator must be rewound — replay measured), 78 (`<unk>` is a learned id, so corruption is invisible), 81 (`no_grad` on the decode loop), 84 (`<unk>` embedding, `[15,3,7]`). None contradicts stdout and none failed to reproduce.

---

## 5. PDF fidelity spot-check (pages 329–354)

| Notebook claim | PDF evidence | Verdict |
| :--- | :--- | :--- |
| Cell 40/41: ManyThings Anki deck `eng-spa.txt`, one tab-separated line per pair ending in a `CC-BY 2.0` tag | p.329 L29–32, p.330 L1–10 | faithful |
| Cell 43: source uses spaCy tokenizers, contraction expansion, Unicode NFC | pp.330–332 (`spacy.blank`, `contractions.fix`, `unicodedata.normalize("NFC", …)`) | faithful |
| Cell 32: GRU is “the layer the source chapter uses inside both halves of its translator” | p.339 `torch.nn.GRU` in the encoder, p.340 in the decoder | faithful |
| Cell 40: filter + pad arithmetic — a pair is dropped when either side exceeds `max_tokens`; a frame holds `<sos>`, up to 10 words, `<eos>` | p.337 `len(in_tokens) <= max_length and len(out_tokens) <= max_length`; p.336 `pad(tokens, max_length=10)` → 12 ids | faithful |
| Cell 1/40: full scale `embed 300 / hidden 128 / batch 256 / 25 epochs / teacher_prob 0.85`, GloVe intentionally omitted | pp.338–339 (`in_feats=300`, `hidden_feats=128`, `batch_size=256`), p.349 (`max_epochs=25`, `teacher_prob=0.85`), pp.346–347 (GloVe 42B.300d) | faithful (omission disclosed) |
| Cell 66: exposure bias and the high/low teacher-probability trade-off | pp.343–344 (trade-off paragraph + “a phenomenon called exposure bias”) | faithful |
| Cell 73: “the experiment the book's warning is about” | pp.343–344 warning; p.348 `teacher_prob=0.85` | faithful |
| Cells 17/32: LSTM `i,f,o=σ(·)`, `g=tanh(·)`, `c_t=f⊙c_{t-1}+i⊙g`, `h_t=o⊙tanh(c_t)`; GRU `r,z,n` | pp.324–325, 327 gate sets | faithful |

Originality: whitespace/punctuation-invariant comparison of notebook Markdown against PDF 329–354 yields **0 shared 40-char and 0 shared 30-char substrings**; the 27-char longest run is a generic phrase. Prose is freshly written.

---

## 6. Artifacts, ownership, offline

- **Artifact I/O:** only `get_artifacts_dir("fixtures/m05_02_seq2seq")` (cell 41); fixture keeps the real deck format (3 tab fields + licence tag), 2756 B, written and read with `encoding="utf-8"`. `pad_ids`/frames are counted, not assumed. No absolute paths, no `sys.path`, no `os.chdir`.
- **Offline behaviour:** on the executed path `FAST_DEMO = True`, so `urlretrieve` (imported cell 1, called only in the `else:` branch of cell 41) never runs; no `requests`/`hf_hub`/`socket`/`http` usage executes. The 8.1 s run needed no network.
- **Device seeding:** `set_seed(123)`, `DEVICE = get_device()`, both printed (cell 1); all batches move with `.to(DEVICE)` (cells 71, 77); cell 12 moves its `nn.RNN` with `.to(DEVICE)`; no `.cuda()` anywhere.
- **Ownership / scratch:** author wrote only the task notebook; QA wrote only refreshed outputs + this report. `artifacts/tmp/` is empty; `books/`, `AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `PROGRESS.md`, `scripts/`, `src/`, `tests/`, `.agents/roles/`, `pyproject.toml`, `uv.lock`, `.gitignore` all have mtimes that predate the author claim. No git operations were run.
- **Duplicates / links:** 0 duplicate or near-duplicate Markdown cells; 8/9 relative links resolve (the ninth is the forward link, see advisory list).

---

## 7. Verdict

**VERDICT: PASS — 10/10 rubric points.**

The notebook is the second revision after a wave-12 FAIL. It executes in **8.1 s** on CPU with zero tracebacks, every one of its 31 code cells reproduces byte-for-byte on an independent replay, all four lesson solutions reproduce their expected output exactly, and every one of the 26 gotchas was re-run and reproduces. The wave-12 defects were factual/ordering problems and all thirteen are fixed — most now *measured inside the notebook* (bias initialisation, `ignore_index` default, ULP ladder via `torch.nextafter`, per-unit bias factors, missing-bias symptom, seed sweep, `nextafter` spacings) rather than merely reworded. The `else:` full-scale path is now internally consistent with the book's filter and pad arithmetic, and the teacher-forcing micro-lesson sits immediately before its first production use. Depth is strong (13 036 words, 26 callouts, 5 diagrams, 4 practice reps), the prose is original, and ownership is clean.

### Blocking fixes required to pass

None.

### Advisory list (non-blocking; recorded for the record, not grounds for FAIL)

1. **Cell 88 (provenance wording).** “Two challenges adapted from the chapter's project list” — the chapter's Challenge Projects on p.354 are 7-1…7-5 (stock prices, disease spread, sentiment, music genre, chatbot); the two exercises here (pad-aware encoder, longer target) are freshly written, not adaptations. Reword to “two extra challenges written for this notebook” or cite a real project.
2. **Cell 88 (forward link).** `m05_03_attention_alignment.ipynb` does not resolve yet: the notebook is not authored (only `m05_01`, `m05_02` exist in `05_sequences/`), though `CURRICULUM.md` declares exactly that path and 8/9 links resolve. Matches the repo-wide not-yet-authored “next notebook” convention (m05_01 review measured 4 such unresolved links of 182).
3. **Cell 39.** “Everything else is the 5.6b cell verbatim” — there is no 5.6b in this notebook; the referenced implementation is `ManualLSTMCell` in cell 21 (lesson 5.6). Stale cross-reference label.
4. **Cell 77 (37 non-blank lines).** Above the 25-line typical target (under the 40-line ceiling). Cells 76 and 78 explain the three helpers and read the outputs, but the walkthrough does not walk every helper line; splitting the three accuracy helpers into two cells would fit the per-cell rhythm better.
5. **Models are not moved with `.to(DEVICE)`** (cells 53, 56, 61; only batches and one demo `nn.RNN` are). Harmless on this CPU-only host (measured `device: cpu`), but on a CUDA host the input/model split would raise.
6. **Cell 23 wording.** “The first two lines of code bracket the constructor” — the bracket is line 1 (`get_rng_state`) and line 3 (`set_rng_state`); the effect claimed (no advance of the global stream) is correct and confirmed by the replay.
7. **Cell 0 title** reads “5.2 — LSTM Gates and Sequence-to-Sequence Translation” while the manifest title is “M5.2 LSTM Gates and Sequence-to-Sequence Models”; cosmetic only, required-lesson headings are verbatim.
8. **Cell 62 wording.** The “squeezed token” gotcha says the GRU “raises a shape error or, worse, silently reads the batch axis as time”; the raising branch is the one that reproduces, the silent branch is hypothetical. (Cell 81's “`.detach()`-less tensors” phrasing likewise describes the hidden-state graph, not the integer token tensor.)

---

## 8. Transition

- `review → in_review` claim by `qa-wf13-m05_02_lstm_seq2seq` at `2026-12-12T18:46:21Z`.
- `in_review → ready_to_integrate` with `--review-report tasks/reviews/m05_02_lstm_seq2seq.md`, `--verified-cmd "qa execute+validate+rubric"`, and the measured QA duration.
- Notebook execution itself: **8.1 s** (wall 9.18 s incl. `uv` startup).

## M0-removal migration (2026-12-15)

Independent QA: `qa-m0-links-1` (not an author of these edits). Link-only migration; task status stays `done` (no `task_ctl` transition).

| Item | Result |
| :--- | :--- |
| Verdict (M0-removal migration) | **PASS** |
| `nb_tool.py validate --require-executed` | **PASS** — `PASS 05_sequences\m05_02_lstm_seq2seq.ipynb (kernel=llm-reasoning-lab, code=31, cells=89)` (exit 0) |
| Backup integrity vs `pre_m0_removal_backup.zip` | **PASS** — 31/31 code-cell sources, all outputs, execution counts, code-cell metadata and notebook metadata identical; cell count/types identical; the only cells that differ are Markdown cell(s) 0 and 72 |
| M0 references / relative links | **PASS** — 0 residual `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` or old lesson-number citations; 10/10 relative links resolve |
| Rewritten link labels | **PASS** — `06_data_loaders` -> **1.8 Training an MLP on handwritten digits**; `07_training_loop` -> **1.3 Loss, gradients, and the first learning step**; cell 72 rewrites “saw in M0 and M7” to M7 plus a resolving **1.3** link. Headings verified verbatim |
| Referenced gap APIs | **PASS** — no M0->new-owner referenced API; non-M0 owner links preserved: `nn.RNN` -> `m05_01_rnn_sequences`, `nn.Embedding` -> `m07_02_dataset_embeddings` |
| `check_course.py --brief` | **PASS** — `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook |

**Cells changed:** Markdown cell(s) 0 and 72 only; 0 code cells (replaced Markdown cells carry regenerated ids; code-cell ids and all non-Markdown fields unchanged).

**Integrity:** every code-cell source, output, `execution_count`, code-cell metadata and notebook metadata is identical to the backup; Markdown differs only in the cleared/rewritten M0 references.

**Findings:** none blocking.

