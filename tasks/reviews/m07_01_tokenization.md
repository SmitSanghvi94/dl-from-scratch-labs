# QA Review — `m07_01_tokenization` (attempt 3, final independent audit)

**Task:** M7.1 Tokens, Byte Pair Encoding, and Chat Templates
**Notebook:** `07_llm_pipeline/m07_01_tokenization.ipynb`
**QA:** `qa-m07-01-final` (fresh, independent — did not write the notebook and did not run either prior review)
**Authorship trail:** `author-wf4` → `qa-wf4` FAIL (8/10) → `author-wf5` retry → `qa-wf5` FAIL (9/10) → `dbg-m07-01-1` debugger fixes → `author-recheck-m07-01` recheck → this audit
**Promoted module / test:** `src/from_scratch_lib/book1/tokenizer.py` · `tests/book1/test_tokenizer.py`
**PDF slice audited:** `b1` pages 39–56 (printed 17–34, confirmed: PDF p. 39 carries printed page "17" and the "Working with text data" chapter opening)
**Notebook contract:** 79 cells / 34 code cells / 45 Markdown cells, kernel `llm-reasoning-lab`
**VERDICT: PASS** (10/10 rubric points)

Cell indexes below are **0-based notebook indexes**, identical to the `[NN]` labels from
`nb_tool.py read-outputs`. All timings are IST (UTC+05:30). No notebook, `src/`, `tests/`,
`books/`, or governance file was edited by this QA pass; the only notebook change is a
refreshed output set from `nb_tool.py execute` (allowed for QA).

---

## 1. Mechanical results (all measured this run)

### 1.1 Execution — rubric 2

```
uv run python scripts/nb_tool.py execute 07_llm_pipeline/m07_01_tokenization.ipynb --device cpu --timeout 60
EXECUTED F:\PyWorkings\LLMTutSebastianRuska\07_llm_pipeline\m07_01_tokenization.ipynb in 6.3s (device=cpu, timeout/cell=60s)
exit code: 0
WALL_SECONDS: 7.42          # includes `uv` interpreter startup
```

**Runtime: 6.3 s** notebook-reported / **7.42 s** wall. Budget 60 s → 10× headroom.
34/34 code cells executed, **0 tracebacks**, output set refreshed and re-validated afterwards.
**QA session duration:** 524 s (claim → transition, includes all independent re-measurement).

### 1.2 Offline re-run (independent, this run) — rubric 8

Two independent offline proofs were run, both with a **fresh empty** `TIKTOKEN_CACHE_DIR`
(outside the repo) and `HTTPS_PROXY`/`HTTP_PROXY`/`ALL_PROXY=http://127.0.0.1:9`, `NO_PROXY=""`.

**A. Kernel-level run through `nb_tool.py execute`:**

```
cache before: 0 files
EXECUTED 07_llm_pipeline\m07_01_tokenization.ipynb in 5.9s (device=cpu, timeout/cell=60s)
OFFLINE_WALL: 6.94s   exit code: 0
cache after: 0 files
```

**B. In-process instrumentation** — all 34 code cells re-executed with
`socket.socket.connect`, `socket.create_connection` and `urllib.request.urlretrieve`
replaced by raisers, `tiktoken.load.read_file`/`read_file_cached` replaced by raisers, and
`tiktoken.get_encoding` wrapped to record calls:

```
OFFLINE net: {"connect": 0, "create": 0, "download": 0, "cache_read": 0, "get_encoding": []}
cache files after: 0 []
173/173 offline checks PASS
```

So the `FAST_DEMO` path performs **no download, no cache read, no socket connect, and never
calls `tiktoken.get_encoding`**. The full-scale `else:` branch was separately proved to be
the only network-dependent path: calling `get_gpt2_encoding()` with a cold cache and blocked
proxies fails at the real download URL
(`ProxyError ... host='openaipublic.blob.core.windows.net' ... /gpt-2/encodings/main/vocab.bpe`).
With the published table present, the same call is offline and returns 50,257 ids / eos
50,256 (§5).

### 1.3 Schema / kernel — rubric 1

```
uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_01_tokenization.ipynb --require-executed
PASS 07_llm_pipeline\m07_01_tokenization.ipynb (kernel=llm-reasoning-lab, code=34, cells=79)
```

Re-validated after the final canonical execution: still **PASS**, exit 0.

### 1.4 `stats --json` snapshot — rubric 3

```json
{
  "total_cells": 79,
  "markdown_cells": 45,
  "code_cells": 34,
  "markdown_words": 12773,
  "avg_words_nontrivial_markdown": 283.8,
  "details_blocks": 5,
  "starter_code_cells": 4,
  "executed_code_cells": 34,
  "tracebacks": 0,
  "has_fast_demo": true,
  "stub_markers": [],
  "path": "07_llm_pipeline\\m07_01_tokenization.ipynb",
  "kernel": "llm-reasoning-lab"
}
```

Depth floors for 4 lessons, all independently re-counted from the cell list:

| Floor | Required | Measured |
| :--- | ---: | :--- |
| Markdown words | ≥ 1600 | **12,773** |
| Code cycles per lesson | ≥ 2 | **6 / 7 / 7 / 12** (cells 2–16 / 17–31 / 32–48 / 49–75) |
| ASCII diagrams | ≥ 3 (≥1/lesson) | **7** (cells 2, 10, 17, 32 ×2, 42, 49) |
| `> **Watch out:**` callouts | ≥ 1/lesson | **4 / 6 / 6 / 11** |
| Key Takeaway + Try it yourself | 1/lesson | **(14, 29, 46, 73)** |
| Starter cells | exactly 1/lesson | **15, 30, 47, 74** (each exactly `# Your code here`) |
| `<details>` solutions | ≥ 1/lesson | **16, 31, 48, 75** (+ book-exercise 78) |
| Stub markers | 0 | **0** (`stub_markers: []`, grep for `TODO`/`FIXME` → 0) |
| Code-cell length | 5–25 target, 40 hard ceiling | lesson cells ≤ **33**; setup cell **44** (see §6.1) |

### 1.5 Module / test — rubric 9

```
uv run ruff check src/from_scratch_lib/book1/tokenizer.py tests/book1/test_tokenizer.py
All checks passed!                                          exit 0

uv run pytest tests/book1/test_tokenizer.py -q
...............        [100%]                               exit 0   (15 passed)

# same suite with empty TIKTOKEN_CACHE_DIR + blocked proxies: 15 passed, exit 0, 0 cache files
```

`INTERFACES.md` §`book1/tokenizer.py` vs the live module — every signature re-measured with
`inspect.signature` this run:

| Contract item | Expected | Measured |
| :--- | :--- | :--- |
| `SPECIAL_TOKENS` | `tuple[str, ...] = ("<|endoftext|>", "<|unk|>")` | `('<|endoftext|>', '<|unk|>')`, `tuple` ✓ |
| `tokenize` | `(text: str) -> list[str]` | `(text: 'str') -> 'list[str]'` ✓ |
| `build_vocab` | `(text, special_tokens=SPECIAL_TOKENS) -> dict[str,int]` | `(text: 'str', special_tokens: 'Sequence[str]' = ('<|endoftext|>', '<|unk|>')) -> 'dict[str, int]'` ✓ |
| `SimpleTokenizerV2.__init__` | `(vocab: Mapping[str,int]) -> None` | `(self, vocab: 'Mapping[str, int]') -> 'None'` ✓ |
| `encode` / `decode` | `list[int]` / `str` | `(self, text: 'str') -> 'list[int]'` / `(self, ids: 'Sequence[int]') -> 'str'` ✓ |
| `vocab_size` | property | `isinstance(SimpleTokenizerV2.vocab_size, property)` → `True` ✓ |
| `get_gpt2_encoding` | `() -> tiktoken.Encoding` | no parameters, annotation `'tiktoken.Encoding'` ✓ |
| Behavior: unknown → `<|unk|>`; decode joins with one space; specials first then sorted | as specified | `encode("kettle") == [1]`, `decode(encode("tea?")) == "tea ?"`, `list(build_vocab("b a b c")) == ["<|endoftext|>", "<|unk|>", "a", "b", "c"]` ✓ |
| `ValueError` validation naming the problem | required by conventions | `vocab must not be empty`; `vocab must contain the unknown token '<|unk|>' (got 1 tokens)`; `duplicate token ids in vocab: [0]`; `special_tokens must be unique` ✓ |

Notebook wrap-up cell **77** executed and printed eight `True` lines, then
`assert all(checks.values())` — re-measured independently: module `tokenize`/`build_vocab`
agree with the inline functions on the whole corpus, `encode`/`decode`/`vocab_size` agree on
a probe containing both an unknown word and a reserved marker, `torch.equal` agrees on the
id tensors, and the `get_gpt2_encoding` contract is checked without calling it.

### 1.6 Ownership, artifacts, scratch — rubric 10

| Check | Result |
| :--- | :--- |
| `artifacts/tmp/m07_01_tokenization/` | **absent** (`artifacts/tmp` has 0 entries) ✓ |
| Files touched by this task | notebook (QA-refreshed outputs), `tokenizer.py` 16:01:12, `test_tokenizer.py` 16:01:28 — both pre-date the debugger claim (16:34) and the recheck claim (16:45), i.e. unchanged since `author-wf5` ✓ |
| `src/from_scratch_lib/book1/__init__.py` | untouched (2026-12-11 19:17:49) ✓ |
| `books/` | `b1` 11-12 19:12:21, `b2` 11-12 19:12:22, `dl` 12-12 13:13:14 — all pre-date the author claim (16:45) ✓ |
| Governance (`AGENTS.md`, `INTERFACES.md`, `CURRICULUM.md`, `pyproject.toml`, `uv.lock`, `common.py`, `test_common.py`) | unchanged during this task; `STYLE_GUIDE.md` mtime 16:34:15 predates the author claim and is an Orchestrator file ✓ |
| Fixture `artifacts/fixtures/book1_tokenization/the-verdict.txt` | 1,476 B, mtime 15:34:09, byte-identical to the inline `CORPUS_TEXT`, written through `get_artifacts_dir()` ✓ |
| tiktoken cache `artifacts/fixtures/book1_tokenization/tiktoken_cache/` | 0 files (fast path never writes it) ✓ |
| Absolute paths / `sys.path` / `os.chdir` / bare `except:` | 0 / 0 / 0 / 0 ✓ |
| Other recently modified files (`01_learning/m01_02`, `m01_03`, `09_reasoning_rl/m09_03`, their task JSONs/reviews) | belong to other concurrent tasks; no evidence attributable to `m07_01` ✓ |

---

## 2. Rubric table — 10 PASS / 0 FAIL

| # | Rubric point | Result | Evidence |
| ---: | :--- | :--- | :--- |
| 1 | Valid `nbformat` v4, kernel `llm-reasoning-lab`, no raw-JSON corruption | **PASS** | `validate --require-executed` → PASS twice (before and after the final canonical run), kernel `llm-reasoning-lab`, 79 cells / 34 code |
| 2 | Clean top-to-bottom CPU run, zero tracebacks, < 60 s when `requires_fast_demo` | **PASS** | 6.3 s (wall 7.42 s), exit 0, 34/34 cells, 0 tracebacks; offline cold-cache run 5.9 s (wall 6.94 s) |
| 3 | All `required_lessons` present, full incremental depth, no rushed tail, no stubs, no > 40-line wall | **PASS** | 4/4 headings exactly at cells **2, 17, 32, 49**; 12,773 md words (avg 283.8); cycles 6/7/7/12; tail lesson 7.4 is the *largest*; `stub_markers: []`; longest lesson cell 33 lines (77, justified cell 78), setup 44 lines (§6.1) |
| 4 | Every `owned_gap_api` has a toy JIT micro-lesson before production use; every `referenced_gap_api` has a reminder + working link | **PASS** | **BPE vocabulary** cells 7→8→9 (before merge loop 11/13); **special tokens** cells 33→34→35 (before `build_vocab` specials at 36); **tiktoken** cells 50→51→52 (before the first `tiktoken.Encoding` at 59). `torch.tensor`/`.long` reminders in cells 0 and 68 link to `../part0_pytorch_foundations/02_tensors.ipynb`, which exists and really teaches both (48× `torch.tensor`, 9× `.long(`, 42× `int64`) |
| 5 | Every non-starter code cell followed by accurate walkthrough; cited shapes/numbers match stdout; concrete reproducing gotcha | **PASS** | **26/26** executing-output fences match live stdout; **5/5** solution expected-output blocks reproduce; **150** cited output lines; 168 independent claim checks all pass. The three previously false assertions now reproduce exactly (§3) |
| 6 | Each lesson ends with Key Takeaway + Micro-Exercise + one starter cell + `<details>` solution | **PASS** | KT/Try-it 14, 29, 46, 73; starters 15, 30, 47, 74 (exact `# Your code here`); solutions 16, 31, 48, 75 (+ book-exercise `<details>` 78) |
| 7 | Fresh original prose, ASCII diagrams on shape/flow changes, balanced renderable LaTeX | **PASS** | **0** shared 7/8/10/14-word shingles vs PDF pp. 39–56, longest shared word run 6 (one technical 6-gram, "for unknown words and document boundaries", §6.2); **7** ASCII diagrams (2, 10, 17, 32×2, 42, 49); **0** `$` delimiters → nothing unbalanced; **0** duplicated ≥8-word sentences |
| 8 | Artifact I/O uses `get_artifacts_dir()`; device uses `get_device()`; `FAST_DEMO = True` + faithful `else:` both valid | **PASS** | `set_seed(123)` + `DEVICE = get_device()` + both prints in cell 1 (`torch: 2.15.0+cpu`, `device: cpu`); corpus + `TIKTOKEN_CACHE_DIR` under `get_artifacts_dir()`; no absolute paths; fast path proved offline (empty cache, blocked proxy, 0 connects / 0 cache reads / 0 `get_encoding` calls); `else:` branch is faithful — real GitHub corpus via `urlretrieve` + published GPT-2 table via `load_encoding(False)` → `get_gpt2_encoding()`, and only that branch needs the network (cold-cache `ProxyError` measured) |
| 9 | Strict ownership; promoted module/test match `INTERFACES.md`, pass ruff + pytest, match inline implementation | **PASS** | ruff `All checks passed!`; pytest 15/15 normal **and** offline (0 cache files after); every contract signature/return matches (§1.5); wrap-up 77 asserts module ≡ inline (8× `True`, all re-verified) |
| 10 | `books/` + governance untouched; `artifacts/tmp/<task_id>/` cleaned | **PASS** | scratch absent; books/governance/`__init__.py` mtimes all pre-date the author claim; no edits attributable to this task outside `owned_files` |

---

## 3. Final retry / debugger fixes verified (the three previously false items)

The debugger (`dbg-m07-01-1`) changed cells 13, 14, 35, 36, 37, 40, 41, 63, 64 and claimed
that the offline concern was already fixed by `author-wf5`. This audit re-measured every one
of those claims **from scratch**, with my own re-implementations of the notebook's algorithms
(not the notebook's stored output) plus the freshly executed cells.

### FAIL-1 → FIXED: cell 35 gotcha (special-token default / empty tuple)

Stored output (cell **36**, `exec=16`) now reads:

```
default id 0: '<|endoftext|>'
empty-specials id 0: '"'
```

and cell **40** (`exec=18`):

```
specials-less tokenizer: KeyError '<|unk|>'
```

Independent re-measurement (my own `build_vocab` re-implementation and a standalone
specials-less tokenizer class, same `tokenize`):

```
build_vocab(raw_text)                       -> id 0 = '<|endoftext|>', id 1 = '<|unk|>'   (186 entries, default layout)
build_vocab(raw_text, special_tokens=())    -> id 0 = '"'                                  (first corpus token)
build_vocab(raw_text, ("<|pad|>",))         -> id 0 = '<|pad|>'                            (moves id 0 to that tuple)
SimpleTokenizerV2(build_vocab(raw_text, ())).encode("tea") -> KeyError: '<|unk|>'
'tea' in default vocabulary: True          (so the crash is NOT an unknown word missing)
```

The rewritten gotcha in cell **35** now states exactly this: omitting the argument gives the
correct specials-first layout, a different tuple moves id 0, an empty tuple leaves id 0 as
`'"'`, and the specials-less tokenizer raises `KeyError: '<|unk|>'` on its first `encode`
*even for a word it knows* because `encode` reads the fallback id first. Every clause
reproduces. **PASS.**

### FAIL-2 → FIXED: cell 14 BPE continuation (no `est`/`west` merges)

Stored output (cell **13**, `exec=6`):

```
merge 4: ('ne', 'we') (weight 7) -> 'newest' = ['newe', 's', 't']
merge 5: ('newe', 's') (weight 7) -> 'newest' = ['newes', 't']
merge 6: ('newes', 't') (weight 7) -> 'newest' = ['newest']
```

Independent re-implementation of `pair_counts` + `merge_pair` + the `max(tally, key=tally.get)`
loop (extended to 6 merges from the same toy frequencies `low`×5 / `lower`×2 / `newest`×7):

```
merge 4..6: ('ne','we') -> 'newe'; ('newe','s') -> 'newes'; ('newes','t') -> 'newest'
possible adjacent pairs after merge 3: [('lo','w'), ('lo','we'), ('we','r'), ('ne','we'), ('we','s'), ('s','t')]
('e','s') present in the tally of any step after merge 1: False
b'est' in trained merges: False    b'west' in trained merges: False
```

The replacement sentence in cell 14 ("there is no `"est"` merge and no `"west"` merge … the
word contains no adjacent `"e"` and `"s"`") is now exactly right, and the merge lines it
quotes are the executed ones. **PASS.**

### FAIL-3 → FIXED: cell 64 merge-table counts (`b' Kettle'`)

Stored output (cell **63**, `exec=28`):

```
space-prefixed merges learned: 153
table learned b' Kettle': False
b'Kettle' id: 573
```

Independent re-measurement — my own byte-level BPE trainer on the same pre-tokenized
`Counter`, not the notebook's `learned_merges`:

```
merges trained: 400;  first 8 = ['he',' t',' a',' s','in',' the',' w','er'];  last = b' gale' (5 bytes)
ranks: 656 = 256 single-byte + 400 merges ; eos 656 ; n_vocab 657
multi-byte ranks starting with a space: 153
b' Kettle' in ranks: False      ranks[b'Kettle']: 573
b' S' / b' of' / b' the' in ranks: True/True/True
b' Silver' in ranks: False  (so ' S' + 'ilver' is genuinely a partial merge)
```

The rewritten cell 64 sentence now says the table learned 153 space-prefixed pieces but
`' Kettle'` was never one of them and `'Kettle'` is its own entry at id 573. That is the
measured truth. **PASS.**

### Offline / `FAST_DEMO` claim (rubric 8) — verified, not re-fixed

`author-wf5` replaced the download with a locally trained table; the debugger re-verified.
This audit re-proved it independently twice (§1.2): 0 network attempts, 0 cache reads,
0 `tiktoken.get_encoding` calls, 0 cache files after the run, notebook still 5.9 s. The
`else:` branch remains the faithful full-book configuration.

### Debugger cell-index delta checked against the notebook as it stands

| Cell | Claimed change | Verified present |
| ---: | :--- | :--- |
| 13 | merge loop `range(3)` → `range(6)` | `for step in range(6)` and six executed merge lines ✓ |
| 14 | quoted block extended; false `'est'`/`'west'` sentence replaced | six quoted lines + dependency-chain explanation; no `est`/`west` prediction ✓ |
| 35 | gotcha rewritten to measured truth | matches §FAIL-1 text ✓ |
| 36 | added `no_specials_vocab` + two layout prints | `default id 0` / `empty-specials id 0` printed ✓ |
| 37 | quoted block + explanation updated | quotes both new lines, explains them ✓ |
| 40 | added executed `broken.encode("tea")` demo | `specials-less tokenizer: KeyError '<|unk|>'` ✓ |
| 41 | quoted block updated; walkthrough explains KeyError | present and accurate ✓ |
| 63 | added the three measured counts | `153` / `False` / `573` printed ✓ |
| 64 | wrong `' Kettle'` sentence replaced | measured-truth sentence + quoted counts ✓ |

---

## 4. Independent claim re-execution (168 checks)

A standalone harness (written for this audit, outside the repo) re-executed all 34 code
cells in order and then re-measured every quoted number, gotcha, ASCII-independent claim and
`<details>` expected output, using its own re-implementations where the claim is algorithmic:

```
executed code cells: 34 | exec errors: []
QUOTED OUTPUT FENCES compared: 26 | matched: 26 | mismatched: 0
SOLUTION BLOCKS: 5 matched, 0 mismatched
CHECK SUMMARY: 168 checks, 168 PASS, 0 FAIL
```

(39 ```text fences total = 26 executing-output fences + 5 solution expected-output blocks
+ 7 ASCII diagrams + 1 wrap-up output block. The wrap-up block's 8 `True` lines are checked
against cell 77's live output by an explicit check.)

Representative cross-checks (quoted → measured, all exact):

| Claim (cell) | Quoted | Measured |
| :--- | :--- | :--- |
| two-space split (4) | `['a', ' ', '', ' ', 'b']`, `pieces: 13`, 7 without capture | identical |
| punctuation pattern (6) | `token count: 10`, 19 raw pieces, underscore → `['my','_','variable']` | identical |
| gotcha: `-` added to class (6) | `--` splits into two tokens | `re.split` → `['word','-','-','word']` ✓ |
| empty-pair tally (12/13) | `ValueError: max() iterable argument is empty` | identical message |
| pair weights (11/12) | `('w','e') 9`, `('l','o') 7`, `('n','e') 7` | `9, 7, 7` ✓ |
| corpus (18/20/21) | `characters: 1464`, `tokens: 322`, `unique tokens: 184`, `longest token: handwriting`, `newline token present: False` | identical; 1464/322 = 4.547 ≈ "4.5"; 322−184 = 138; `'the'`/`'The'` are distinct ids |
| vocabulary ids (22/23) | id 0 `'"'`, last entry `('you', 183)` | identical |
| V1 passage (26/27) | `[23, 91, 167, 53, 4, 23, 126, 55, 103, 48, 4]`, `The`→23 ×2, `.`→4 ×2, round trip `True` | identical; `tokenize("cold .") == ['cold','.']` |
| OOV crash (28/29) | `KeyError: 'Hello'` | identical |
| special vocab (36/37) | size `186`; default id 0 `'<|endoftext|>'`; empty id 0 `'"'`; V1 id 23 `The`; V2 id 23 `Silver`; `The` → 25 | identical, independently re-derived |
| separator join (40/41) | `[25, 1, 1, 40, 1, 6, 0, 1, 90, 1, 1, 6]`, `6 of 12`, ids decode to `The at . <|endoftext|> kept` | identical |
| smooshed marker (40) | `['tea', '.', '<|endoftext|>Later']` | identical |
| unk collapse gotcha (39) | 4 different unknowns == 1 repeated 4× | `[1,1,1,1]` both ✓ |
| chat prompt (43/45/46) | `33` tokens, `25` unknown, `['<|im','_','start|>']`, first 6 tokens, decoded starts `<|unk|> <|unk|> <|unk|> You` | identical |
| tiktoken toy (51/52) | `[257, 32, 259]`, `['tea',' ','pot']`, `261`, `{'<|endoftext|>'}`, `0.14.0` | identical; `257`=`tea`, `32`=space, `259`=`pot` |
| corpus pre-tokenize (53/54) | `330` pieces, tiles `True`, `189` distinct, `' the' 24`, `',' 20`, `'.' 18`, longest `' handwriting'` | identical; `encode(" the") != encode("the")` |
| merge pass (55/56) | `[b'll', b'l']` vs `[b'll', b'll']` | identical |
| corpus BPE (63/64) | `384` tokens, `3.812`, first 8 ids/pieces, round trip `True`, `153`, `False`, `573` | identical |
| invented word (65/66) | `[71,108,323,109,263,104,97,437]`, 8 pieces rejoin `True` | identical |
| accented bytes (65/66) | `[99,97,102,195,169]`; per-id `\ufffd`; full decode `café` | identical; `é` = `b'\xc3\xa9'`, per-id join ≠ `café` |
| eos + dtype (67/68) | `[656]`, `shape=(12,)`, `torch.int64`, trailing `10`s are newlines | identical |
| division dtype (69/70) | `torch.float32`; `65→32.5`, `573→286.5`; `(truncated*2) != first_ids` → `True` (4 odd ids) | identical |
| chat via BPE (71/72) | `99` tokens, `<|im_start|>` = 10 ids, round trip `True` | identical |
| `allowed_special` / bypass (71/72) | `ValueError: Encountered text corresponding to disallowed special token '<|endoftext|>'.`; `[656]`; bypass 12 ordinary pieces; `656` absent | identical |
| solution cells (16/31/48/75/78) | `10` tokens; `[23,160,88,85,113,4]`; `20`/`16`; `9` tokens + pieces + `int64`; `[84,104,270,110,119,527]` + word-level `[1]` | all identical |

---

## 5. Full-mode (`else:`) facts verified from the published table

The fast path does not exercise GPT-2's table, so the full-mode numbers quoted in cells 46/49/
68/76 and in `tokenizer.py`'s docstring were checked against the real published files (a warm
content-addressed cache exists on this host; it was **copied to a temp dir** and read with
proxies blocked, so no download happened):

```
n_vocab: 50257        eos encode: [50256]        name: gpt2
special_tokens_set: {'<|endoftext|>'}            decode(50256): '<|endoftext|>'
cache files: [('6c7ea1…', 1042301), ('6d1cbe…', 456318)]     total 1,498,619 B ≈ 1.4 MiB
```

That confirms, exactly as written: two files of **1,042,301** and **456,318** bytes, about
1.4 MiB; **50,257** ids with `<|endoftext|>` at **50,256**; and the claim that only the `else:`
branch needs the network.

---

## 6. Minor observations (non-blocking)

1. **Cell 1 (setup) is 44 lines**, above the 40-line hard ceiling — but it is the
   anatomy-mandated setup cell (imports + `FAST_DEMO`/`else` branches + `BPE_SPLIT_PATTERN` +
   cache pin), not a lesson code wall. Every lesson code cell is ≤ 33 lines, and the cells
   over the 25-line target (11, 18, 59, 77) carry explicit justifications in cells 10, 19, 60
   and 78. Rubric 3's "> 40-line undigested wall" applies to lesson cells, none of which
   approach it.
2. **Cell 0 prerequisite phrasing:** "introduced the three helpers (`set_seed`, `get_device`,
   `show_tensor`) this page calls in every lesson". Set-up calls `set_seed`/`get_device` once
   (cell 1) and `show_tensor` once (cell 67), so "in every lesson" is loose. The APIs *are*
   genuinely used and linked; this is a one-phrase nit, not a behavioural claim.
   Suggested (next pass only): "…the three helpers (`set_seed`, `get_device`, `show_tensor`)
   this page uses."
3. **Cell 78 forward link** `m07_02_dataset_embeddings.ipynb` does not resolve yet (notebook
   not authored; accepted project convention, 3/12 notebooks). All five other relative links
   resolve, including `../part0_pytorch_foundations/02_tensors.ipynb` from cells 0 and 68.
4. **Stream chunking:** cells 18/36/63 store their output as several `stream` messages
   (`volatile` print args), so `nb_tool.py read-outputs` renders e.g. `vocab size:` / ` 186`
   on two lines. In Jupyter the chunks render contiguously as `vocab size: 186`, which is what
   the Markdown fences quote; my in-process comparator (which concatenates per-write chunks)
   matched all 26 fences exactly. Not a defect.
5. **Cell 35's `("<|pad|>",)` illustration is stated, not executed inline** (cell 36 prints the
   default and empty-tuple layouts only). It reproduces exactly when run (measured: id 0
   becomes `'<|pad|>'`), and it is the wording the previous QA report itself recommended.
   Rubric 5 is satisfied because no quoted output or count is involved; keeping it prose-only
   is acceptable.
6. **`DEVICE` is resolved and printed but no tensor is moved** — this notebook has no model
   or GPU-relevant tensor, so there is nothing to `.to(DEVICE)`; no `.cuda()` anywhere.

---

## 7. Verdict

**VERDICT: PASS** — 10/10 rubric points.

This attempt 3 has fixed all three measured, non-reproducing claims from the previous review,
and this fresh audit confirms each fix by re-deriving the values independently rather than
re-reading the author's outputs:

1. **Rubric 5 / cell 35** — default `build_vocab` puts `<|endoftext|>` at id 0,
   `("<|pad|>",)` moves id 0 to `<|pad|>`, `()` leaves id 0 as `'"'`, and a specials-less
   `SimpleTokenizerV2` raises `KeyError: '<|unk|>'` on its first `encode` (even for the known
   word `tea`), because `encode` reads the fallback id first. Reproduced exactly.
2. **Rubric 5 / cell 14** — merges 4–6 are `('ne','we') → 'newe'`, `('newe','s') → 'newes'`,
   `('newes','t') → 'newest'`; `'est'` is not an adjacent pair once `(w,e)` is merged, and
   neither `b'est'` nor `b'west'` is a merge symbol anywhere in the trained 400-merge table.
3. **Rubric 5 / cell 64** — the table learns **153** space-prefixed pieces, `b' Kettle'` is
   **absent**, and `b'Kettle'` is a merged entry with id **573**; `' S'`+`'ilver'` is a genuine
   partial merge (`b' Silver'` absent).

Everything else is strong and was re-measured, not assumed: 6.3 s execution with zero
tracebacks that is genuinely offline (5.9 s with a freshly emptied `TIKTOKEN_CACHE_DIR` and
blocked proxies; 0 connects / 0 cache reads / 0 `get_encoding` calls under instrumentation);
4/4 required lessons with JIT micro-lessons for all three owned gap APIs and reminders for
both referenced APIs; 12,773 Markdown words with **26/26** quoted output fences and **5/5**
solution blocks reproducing character-for-character and 168/168 independent claim checks
passing; zero 7-gram prose overlap with PDF pp. 39–56; 7 ASCII diagrams and 0 unbalanced
LaTeX; a promoted module that matches `INTERFACES.md` signature-for-signature with ruff clean
and 15/15 pytest green **offline**; a wrap-up cell proving module ≡ inline; and clean
ownership/scratch hygiene.

**Transition:** `in_review → ready_to_integrate` with this report.

---

## M0-removal migration (2026-12-15)

| Task | Verdict | Cells changed | Integrity | Findings |
| :--- | :--- | :--- | :--- | :--- |
| `m07_01_tokenization` | **PASS** | Markdown cells [0, 68] only (2 of 79) | Code cells, outputs, `execution_count`, notebook metadata and `nbformat` identical to `artifacts/archive/pre_m0_removal_backup.zip`; all relative links resolve | None blocking |

**Independent verification (`qa-m0-links-2`, did not author these edits):**
- `uv run python scripts/nb_tool.py validate 07_llm_pipeline/m07_01_tokenization.ipynb --require-executed` → PASS.
- Rewrites (5 links): `part0_pytorch_foundations/02_tensors.ipynb` → `../01_learning/m01_01_neuron_classification.ipynb`; labels `1.0 Tensors, computation graphs, and gradients` (cells 0, 68) plus API labels `torch.tensor`, `.long`.
- Labels match targets: lesson-number labels are exact heading matches in the owner notebooks (M1.1 §1.0/§1.2/§1.3, M1.2 §1.5/§1.6/§1.7/§1.8, M1.3 §2.1/§2.4, M2.3 §2.14); API/helper labels point to the notebook that owns/teaches them.
- Referenced gap APIs: `torch.tensor` and `.long` (owner `m01_01_neuron_classification`) each have a reminder and resolving owner link at cells 0 and 68.
- Preservation: No non-M0 referenced APIs; pre-existing cell 78 link to `m07_02_dataset_embeddings.ipynb` preserved; no non-M0 local link lost.
- Integrity against `artifacts/archive/pre_m0_removal_backup.zip`: same cell count and cell types; every code cell (source, outputs, `execution_count`, metadata, id) and notebook `metadata`/`nbformat` are identical; only the listed Markdown cells differ.
- Changed Markdown cells carry new nbformat cell ids (expected `replace-cell` artifact); no code or output cell changed.
- `uv run python scripts/check_course.py --brief` → `checked 46 tasks, 46 notebooks: 0 problems`; no failure names this notebook.
- Banned-reference scan of every Markdown, code and output cell: 0 hits for `part0_pytorch_foundations`, `M0`, `P0`, `p0_0`, `Part 0` and old M0 lesson numbers; all relative links resolve.
