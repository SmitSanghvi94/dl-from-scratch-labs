# STYLE_GUIDE.md — The Enki Notebook Standard

This document is the **contract** between the Orchestrator and every Author and QA
agent. A notebook that does not satisfy this guide is not finished, no matter how
correct its code is.

The goal is not "notes about a book." The goal is a patient teacher sitting beside a
beginner: first the *why*, then a tiny runnable experiment, then a line-by-line
reading of what just happened, then a deliberate practice rep — repeated until the
reader has built the real thing with their own hands.

---

## 1. Audience and voice

- Assume **zero prior PyTorch**. Assume the reader can write a Python `for` loop and
  knows what a function argument is; assume nothing else.
- Write in warm, plain English. Prefer "we" and "you" over passive voice.
- Define every symbol the first time it appears. If a formula uses $d_{model}$, say
  "the width of the model's hidden vectors" in the same paragraph.
- Never write telegraphic bullet dumps where an explanation belongs. Bullets are for
  prerequisites, lesson lists, and checklists — not for teaching a concept.
- Do not copy sentences, exercise wording, figure captions, or code comments from
  the source PDFs. The PDFs are for **coverage and correctness** only. Every analogy,
  diagram, walkthrough, and exercise is written fresh for this course.
- No hype, no filler ("simply", "just", "obviously", "as everyone knows"). A beginner
  who feels stupid stops reading.

---

## 2. Non-negotiable principles

1. **Executable, not illustrative.** Every notebook runs top to bottom on CPU.
2. **No hallucinated output.** Any number, shape, dtype, loss, probability, or token
   quoted in Markdown must match the executed cell output exactly.
3. **Offline by default.** `FAST_DEMO = True` must not need the network, API keys,
   gated Hugging Face repos, or downloads larger than 20 MB.
4. **Original prose.** 100% fresh wording; the source book is a reference, not a
   template.
5. **One idea per code cell.** Assemble complex code in 2–4 small steps, never one
   hundred-line dump.
6. **Every lesson ends with practice.** Key Takeaway → Micro-Exercise → empty starter
   cell → collapsible solution.
7. **Respect ownership.** Touch only `owned_files` plus `artifacts/tmp/<task_id>/`.

---

## 2b. Teaching contract (supersedes older cell-order rules)

Every notebook follows the **Teaching contract** in `AGENTS.md`: one book passage -> one tiny code cell -> one literal reading of the code and its output, repeated. Key values are quoted inline; every new library or matplotlib call is explained at first use; figures are phone-width; code cells are one idea with lines <= 60 chars. The five skills in `.agents/skills/` are used by trigger (formula bridge, shape trace, predict-first experiments, hint ladders, hygiene audit). Where older sections below conflict (for example the 60 s budget or offline-only defaults), the contract and the current `AGENTS.md` win.

## 3. Notebook anatomy (exact cell order)

### Cell 0 — Markdown: header

Must contain, in this order:

```markdown
# <Number> — <Human title>

**Module:** M1 · Learning from data  |  **Source:** LLM book (`b1`)  |  **Topic:** Tensors
**Printed pages:** 258–260  ·  **PDF pages:** 280–282

<2–3 sentence hook: what the reader will be able to do by the end, and why it matters.>

## Prerequisites
- [Notebook title](../relative/path.ipynb) — one clause about what it taught.

## What you will learn
1. <lesson 1 title>
2. <lesson 2 title>
3. <lesson 3 title>

## New PyTorch features unlocked here
| Feature | What it does | Tiny example |
| :--- | :--- | :--- |
| `torch.foo` | one-line purpose | `torch.foo(x)` |

## Previously learned features used
- [`torch.bar`](../owner/notebook.ipynb) — one-line reminder.
```

For the very first notebook in the course, replace Prerequisites with "No prior
PyTorch experience needed."

### Cell 1 — Code: setup

```python
import torch
from from_scratch_lib.common import get_device, set_seed, show_tensor, get_artifacts_dir

set_seed(123)
DEVICE = get_device()
print("torch:", torch.__version__)
print("device:", DEVICE)

# Flip to False to run the full-book configuration (faithful sizes/downloads).
FAST_DEMO = True
if FAST_DEMO:
    config = {...}   # tiny deterministic fixture sizes
else:
    config = {...}   # complete faithful book configuration
```

Rules:
- Add every import the notebook needs (standard library, torch, numpy, matplotlib as
  required). No hidden imports later.
- Call `set_seed(123)` before creating any random tensor.
- Print `torch.__version__` and `DEVICE` exactly as above (QA checks for this).
- When `requires_fast_demo` is true, define `FAST_DEMO = True` at the **top** of the
  setup cell with the full configuration directly below in the `else:` branch. Both
  branches must be syntactically valid and semantically faithful.
- Never leave a device-specific `.cuda()` call hardcoded. Move tensors/models with
  `.to(DEVICE)`.

### Per-lesson cell rhythm

Repeat the following block for **every** entry in the task's `required_lessons`.
Each "cycle" is Markdown → Code → Markdown walkthrough.

1. **Markdown — Lesson heading and intuition.**
   - `## <number> <lesson title>` (for example `## 1.2 Why gradients need a graph`).
   - Minimum ~120 words for a major concept (more is fine; padding is not).
   - Explain *what* it is, *why* we need it, and *where* it will be used in the real
     model, **before** any code.
   - Include an ASCII diagram whenever a shape, mask, cache, or data flow changes.
   - Use LaTeX only when it genuinely clarifies; define every variable in words.

2. **Code — incremental micro-step.**
   - 5–25 lines is the target; 40 lines is a hard ceiling without an explicit
     justification in the walkthrough.
   - One idea per cell. No undefined variables, no missing imports, no "..." magic.
   - Print or `show_tensor(...)` every tensor whose shape/dtype/device changes.
   - Keep assertions close to the claim they verify (`assert x.shape == (...)`).

3. **Markdown — line-by-line walkthrough and output reading.**
   - Walk through every non-trivial line of the preceding code cell.
   - Quote the **actual executed output**, in a fenced block, and explain what each
     printed number/shape means.
   - Add a `> **Watch out:** ...` callout describing a real bug a beginner would hit:
     shape mismatch, silent broadcasting, in-place autograd error, missing
     `optimizer.zero_grad()`, `.train()` vs `.eval()`, forgetting `device=...`,
     dtype mismatch, off-by-one mask, stale KV cache, and so on.
   - Never write "as you can see" without saying what to see.

4. Repeat steps 1–3 **2–4 times per lesson**. A lesson with a single code cell and a
   single walkthrough is under-built unless the concept is genuinely one line.

5. **Markdown — Key Takeaway and Micro-Exercise.**
   - One or two sentences that compress the mental model.
   - `### Try it yourself` with one small, concrete task (2–8 lines of code).

6. **Code — empty starter cell.**
   - Exactly a short comment stub, for example `# Your code here`.
   - This cell is allowed to remain unexecuted (nb_tool treats it as a starter cell).

7. **Markdown — collapsible solution.**

```markdown
<details><summary>Hint &amp; solution</summary>

<one-sentence hint>

```python
# clean, runnable solution
...
```

Expected output:

```text
<the exact output the reader should see>
```
</details>
```

### Final cell — markdown wrap-up

- 2–4 sentence recap of what was built.
- Relative link to the next notebook and one sentence about how it builds on this one.
- Optional freshly-worded **Book exercises** adapted from the exercise appendix,
  always inside `<details>` with solutions.
- If `promoted_module` is set, add a **Chapter wrap-up & library check** Markdown +
  Code pair that imports the promoted module and asserts it matches the inline
  implementation on a seeded tensor (`torch.allclose` or exact equality).

---

## 4. Cell-level craft

### Markdown

- Headings: `#` only for the notebook title, `##` for lessons, `###` for sub-parts.
- Use tables for shape bookkeeping and API summaries; use prose for reasoning.
- ASCII diagrams must be inside fenced code blocks and aligned. Example:

```text
input ids        (B, T)
     │
     ▼
token embedding  (B, T, C)
     │
     ▼
attention        (B, T, C)  ← causal mask hides the future
```

- LaTeX: `$...$` inline, `$$...$$` display, balanced delimiters, no `\text` with
  accents that Jupyter cannot render. Prefer simple notation.
- Links to other notebooks must be **relative** and must resolve on disk.
- No bare URLs to gated resources. No instructions that require a paid API key.
- Presentation layer (course-wide): every notebook opens with a dark
  Catppuccin-Mocha-style **visual roadmap** and every lesson opens with a
  **lesson slide** showing its numbered section map, generated via
  `from_scratch_lib.slides` (`show_notebook_roadmap`, `show_lesson_slide`).
  The first notebook of each module also carries an original **module mental
  model** flow (`show_mental_model`). Notebooks carry RISE `slideshow`
  metadata (title, roadmap, mental model, and lesson-opener cells are slides;
  setup/style are skipped; content cells are subslides). Keep these figures
  original, offline, deterministic, and free of copied book/repo assets; use
  bright pastel accents on dark cards and keep the underlying teaching figures
  readable. Callout accents (🚨 Watch out, 👀 What to read, 💡 Why it matters)
  belong in the text after the exact Markdown marker so heading and callout
  checks keep working.

### Code

- Import at use site only if the setup cell would become bloated; otherwise put it in
  setup.
- Determinism: no unseeded `torch.rand*`, `random`, or `numpy.random`.
- Prefer explicit shapes in comments: `# (B, T, C) = (2, 8, 16)`.
- Close figures if you create several (`plt.show()` is enough in notebooks; call
  `plt.close(fig)` in loops to avoid memory growth).
- Keep CPU cost low: tiny batch sizes, tiny sequence lengths, few steps. Use
  `FAST_DEMO` to shrink dimensions, never to skip the real code path.
- Do not silence errors with bare `except:`. If a failure is expected, use
  `try/except SpecificError` and explain it.

### Walkthroughs

- Cite outputs verbatim in a fenced block. If the cell printed
  `loss: 3.4211`, write `loss: 3.4211`, not "about 3.4".
- Explain shapes in words: "the leading 2 is the batch dimension; the 8 is sequence
  length; the 16 is the embedding width."
- State the invariant the code is enforcing, then show that the output satisfies it.
- Gotcha callouts must be specific to the code just shown, not generic advice.
- **Every gotcha claim must be executed before it is written.** Run the failing (or
  apparently failing) expression and quote its real result or exception verbatim.
  Never assert "this raises X" or "this silently does Y" from memory: PyTorch changes
  between versions, and QA will re-run it. A gotcha that does not reproduce is a
  rubric-5 failure even when every other cell is perfect.
- **Prefer a gotcha demonstrated by the code cell immediately above.** Do not add
  claims about APIs, dtypes, or edge cases that the cell did not exercise. If a claim
  cannot be shown by running code, remove it or turn it into prose without a
  behavioural assertion.
- **Any count, index, width, or "N characters/spaces/keys" claim must be measured**
  with `len()`, `repr()`, or the actual printed output, not estimated. QA re-measures
  every one of these.

---

## 5. Depth floors (anti-truncation)

A notebook of `L` lessons must meet all of these:

| Requirement | Floor |
| :--- | :--- |
| Markdown words, total | ≥ 1200 for 3 lessons, ≥ 1600 for 4, ≥ 2000 for 5 |
| Words per major concept | ≥ 120 |
| Code-cell cycles per lesson | ≥ 2 (Markdown → Code → Markdown) |
| ASCII diagrams | ≥ 1 per lesson that changes a shape/flow, ≥ 3 per notebook |
| `> **Watch out:**` callouts | ≥ 1 per lesson |
| `<details>` solutions | ≥ 1 per lesson (plus wrap-up exercises if any) |
| Starter code cells | exactly 1 per lesson |
| Code cell length | 5–25 lines typical, 40 hard ceiling |
| Cited outputs | every non-trivial value quoted matches executed stdout |
| Stub markers | zero (`TODO: write explanation`, `# ... rest of code`, `pass  # implement later`) |

If the source chapter is dense, the task must have been split (`a`/`b`/`c`) before
authoring. Do **not** compress the tail of a chapter to finish. Report a needed split
via `tasks/requests/<task_id>.md` instead.

---

## 6. Offline-safe `FAST_DEMO`

`FAST_DEMO = True` is the default execution path and must finish in **under 60 seconds
on CPU**, with no network access.

Pattern for chapters that normally download datasets or weights:

```python
FAST_DEMO = True

if FAST_DEMO:
    # 1. Build a tiny deterministic fixture with the SAME format as the real asset.
    fixture_dir = get_artifacts_dir("fixtures/book1_ch05")
    ckpt_path = fixture_dir / "tiny_gpt2.safetensors"
    if not ckpt_path.exists():
        torch.save(model.state_dict(), ckpt_path)  # or safetensors.torch.save_file
    # 2. Load it through the SAME loader function used in the full path.
    state = torch.load(ckpt_path, map_location=DEVICE)
else:
    # Complete, faithful download/training/evaluation configuration.
    from huggingface_hub import hf_hub_download
    ckpt_path = hf_hub_download("gpt2", "model.safetensors")
    state = load_real_weights(ckpt_path)
```

Rules:
- The fixture must share the real file extension, key names, and loader code path.
- No giant fixtures committed to git; everything lives under `get_artifacts_dir()`.
- The `else:` branch must be complete and correct, even if the host cannot run it.
- Notebooks that need GPT-2/Qwen3 weights, spam CSV, instruction JSON, MATH-500, or
  Gutenberg text must synthesise deterministic fixtures in fast mode.
- Add a Markdown note at the top of the relevant lesson explaining what changes when
  `FAST_DEMO = False`.

---

## 7. Just-in-time gap-API micro-lessons

Every API in a task's `owned_gap_apis` gets a dedicated micro-lesson **immediately
before** its first production use:

1. One Markdown paragraph: what the API does and why the next code needs it.
2. One tiny code cell on toy data (2–8 lines), with shape/dtype printed.
3. One short walkthrough of the toy output.

Then the chapter code may use it. Never introduce an API for the first time inside a
large model-building cell.

Every API in `referenced_gap_apis` gets a one-sentence reminder plus a relative link
to the owner notebook, for example:
"`torch.tril` (taught in [Causal attention](../book1_llms_from_scratch/b1_ch03b_causal_multihead_attention.ipynb)) keeps only the lower triangle."

Never re-teach a referenced API in full and never skip it silently.

---

## 8. Promoted modules and tests

When a task sets `promoted_module`:

- The notebook builds the component inline, step by step, first.
- The module contains the clean, typed, documented final implementation, matching
  `INTERFACES.md` exactly (names, arguments, shapes, return types).
- The test file imports from the module path (not the notebook) and checks shapes,
  edge cases, gradient flow, and determinism on a fixed seed.
- The notebook's final wrap-up asserts the module and the inline version agree.
- `uv run ruff check <module> <test>` and `uv run pytest <test>` must pass.
- Never edit `__init__.py`; the Integrator wires exports.

---

## 9. Files, links, and artifacts

- All reads/writes of datasets, weights, tokenizers, images, and scratch files go
  through `get_artifacts_dir(...)`.
- No absolute paths. No `sys.path` hacks. No `os.chdir`.
- Relative notebook links only, verified to resolve.
- Delete `artifacts/tmp/<task_id>/` before transitioning to review.
- Never touch `books/`, `PROGRESS.md`, `pyproject.toml`, `INTERFACES.md`,
  `CURRICULUM.md`, `scripts/`, or any `__init__.py`.

---

## 10. The 10-point QA rubric (pass = 10/10)

| # | Check | How QA verifies it |
| ---: | :--- | :--- |
| 1 | Valid `nbformat` v4 schema, kernel `llm-reasoning-lab`, no raw-JSON corruption | `nb_tool.py validate` |
| 2 | Clean top-to-bottom CPU execution, zero tracebacks, < 60 s when `requires_fast_demo` | `nb_tool.py execute --device cpu --timeout 60` (record seconds) |
| 3 | Every `required_lessons` item present, full incremental depth, no rushed tail lesson, no stub markers, no >40-line undigested code wall | `nb_tool.py stats`, read cell list |
| 4 | Every `owned_gap_apis` API has a toy-tensor JIT micro-lesson before production use; every `referenced_gap_apis` has a reminder + working link | inspect cells, grep for API, verify link target |
| 5 | Every non-starter code cell is followed by an accurate walkthrough; claims about executed behavior/output match actual stdout, with a concrete reproducing gotcha. Prose-only page citations, character/line counts, and provenance wording are **advisory** unless they contradict executed output | `read-outputs` cross-check + re-run gotchas |
| 6 | Every lesson ends with Key Takeaway + Micro-Exercise + starter cell + collapsible `<details>` solution | `stats` + cell walk |
| 7 | Fresh original prose (no verbatim passages), ASCII diagrams on shape/flow changes, balanced renderable LaTeX | spot-check PDF pages vs notebook, scan delimiters |
| 8 | Artifact I/O uses `get_artifacts_dir()`; device uses `get_device()`; `FAST_DEMO = True` and faithful `else:` both valid when required | code inspection |
| 9 | Strict file ownership; promoted module/test (if any) match `INTERFACES.md`, pass ruff + pytest, and match the inline implementation | `git status`/file mtimes, `ruff`, `pytest`, wrap-up cell |
| 10 | `./books/` and governance files untouched; `artifacts/tmp/<task_id>/` cleaned | ownership audit, dir check |

A single FAIL sends the task back to `queued` with numbered, cell-indexed fixes. QA
never edits the notebook itself.

---

## 11. Revision protocol

On a QA retry, the Author must:

1. Read `tasks/reviews/<task_id>.md` in full.
2. Address **every** numbered item, not only the first one.
3. Patch cells with `nb_tool.py replace-cell` / `insert-cell`; never rebuild blindly
   and never hand-edit JSON.
4. Re-execute and re-verify every quoted number after any code change.
5. Re-run `validate --require-executed` and `stats`.
6. Transition to `review` again with the measured duration.

If the fix requires a governance change (new dependency, interface change, chapter
split), escalate to `tasks/requests/<task_id>.md` instead of editing governance files.

---

## 12. Canonical miniature example

A conforming three-lesson notebook is roughly:

```text
[0]  md   Title, part/book/chapter, page range, hook, prerequisites, lesson list, API table
[1]  code setup: imports, set_seed, DEVICE, FAST_DEMO + else config
[2]  md   Lesson 1 heading + intuition + ASCII diagram
[3]  code micro-step 1 (5–15 lines), prints shape/dtype/device
[4]  md   walkthrough of cell 3, exact output, Watch out callout
[5]  code micro-step 2 (5–15 lines)
[6]  md   walkthrough of cell 5, exact output, Watch out callout
[7]  md   Key Takeaway + Try it yourself
[8]  code starter stub
[9]  md   <details> hint & solution </details>
[10] ... repeat pattern for lessons 2 and 3 ...
[last-1] code library check (only when promoted_module is set)
[last]   md   wrap-up, next notebook link, optional book exercises
```

When in doubt, prefer **one more small cycle** over one more paragraph. The reader
should be typing along, not reading a wall of text.
