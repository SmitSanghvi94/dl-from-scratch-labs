# AGENTS.md — Deep Learning → Modern LLM Lab Handbook

This is the persistent onboarding guide for every human or agent working here.
Read it first. Deeper standards live in `STYLE_GUIDE.md`, `CURRICULUM.md`, and
`INTERFACES.md`.

## Mission

Build a **fundamentals-first deep learning course** that ends with modern LLM
architectures, reasoning models, and deployment. It is delivered as executable,
executed, verified Jupyter notebooks, starting from zero PyTorch knowledge.

**The course does not follow any book's table of contents.** The three books are
authoritative *references* for coverage and correctness; the module order, lesson
titles, examples, exercises, and notebook structure are designed as a learning path.
See `CURRICULUM.md`. **PyTorch is taught just in time**: there is no standalone
PyTorch-fundamentals module. Tensors and autograd are introduced in M1.1, modules and
data loaders in M1.2, checkpointing in M1.3, `nn.Module` subclasses in M2.3, and every
later notebook teaches each new API where it is first needed, then links back.

## Course modules

| Module | Theme |
| :--- | :--- |
| M1 | Learning from data + just-in-time PyTorch: tensors/autograd → neuron → MLP → multiclass → regression → batches/splits → checkpoints |
| M2 | Training deep networks: optimizers, regularization, normalization, schedules, debugging |
| M3 | Convolutional vision: convolutions, CNNs, augmentation, transfer learning |
| M4 | Representation learning: autoencoders, VAEs, U-Nets, self-supervised |
| M5 | Sequences: RNN/LSTM, seq2seq, attention |
| M6 | Transformers and modern LLM architectures: self-attention, GPT, ViT, Qwen3 |
| M7 | LLM pipeline: tokenization, pretraining, decoding, GPT-2 weights, classification, instruction tuning, LoRA |
| M8 | Generative models: GANs, diffusion, text-to-image |
| M9 | RL and reasoning: Q-learning, DQN, verifiers, inference scaling, GRPO, distillation |
| M10 | Deployment: KV cache, torch.compile, batching, chat UI, capstone |
| M11 | Electives: graph neural networks, active learning, reservoir computing |

## Source books (read-only; gitignored)

Both the files and their folder are strictly read-only: never move, rename, modify,
delete, copy outside `books/`, stage, or commit them.

| Alias | Exact filename | Pages | Printed offset | Role |
| :--- | :--- | ---: | :--- | :--- |
| `dl` | `[The BOOK of… 2026-jan 6] Deep Learning Crash Course_ A Hands-On, Project-Based Introduction to Artificial Intelligence{Giovanni Volpe (Author), Benjamin Midtvedt (Author), Jesús Pineda (Author), Henrik Klein Moberg.pdf` | 683 | +30 | deep-learning fundamentals and projects |
| `b1` | `Build a Large Language Model (From Scratch).pdf` | 370 | +22 | LLM architecture, pretraining, fine-tuning |
| `b2` | `Build a Reasoning Model (From Scratch).pdf` | 440 | +25 | reasoning, RLVR/GRPO, distillation, deployment |

### Windows long-path warning

The `dl` filename is 219 characters and its full path is 260 characters, which
exceeds the default Windows `MAX_PATH`. **Never open it with a normal path.**
`scripts/inspect_pdf.py` accepts the alias `dl` and internally uses the `\\?\`
extended-length prefix. All three aliases (`dl`, `b1`, `b2`) work:

```powershell
uv run python scripts/inspect_pdf.py info dl --json
uv run python scripts/inspect_pdf.py info b1
uv run python scripts/inspect_pdf.py info b2
```

Task manifests store the real `pdf_path`; when calling `inspect_pdf.py`, pass the
alias from the table above (or the exact path, which the resolver also matches).

Authoritative scan outputs: `tasks/meta/dl_scan.json`, `book1_scan.json`,
`book2_scan.json`. Page numbers passed between agents are **1-indexed physical PDF
pages**, inclusive. Never load a whole PDF: `pages` refuses ranges wider than 35
pages unless `--force` is used.

## Host environment (measured)

| Fact | Value |
| :--- | :--- |
| OS / arch | Windows 11, x86_64 |
| Python | 3.12.12 (managed by `uv`) |
| PyTorch | 2.15.0+cpu |
| Accelerators | **CPU only** (no CUDA, no XPU, MPS unavailable on Windows) |
| Kernel | `llm-reasoning-lab` |
| Deep-learning extras | `torchvision`, `scikit-learn`, `scipy` (for M3/M4/M8/M11) |

Because the host is CPU-only, every notebook runs `FAST_DEMO = True` on CPU.
`get_device()` still selects the best device generically; QA forces `cpu` through
`LLM_LAB_DEVICE=cpu`.

### Dependency decisions

Managed **only** through `uv` (`uv sync --all-groups`; never raw `pip install`).

- Core: `torch>=2.10,<3` (2.15.0+cpu), `numpy`, `matplotlib`, `matplotlib-inline`,
  `tqdm`, `jupyterlab`, `ipykernel`, `nbformat`, `nbconvert`,
  `torchvision`, `scikit-learn`, `scipy`.
- `book1`: `tiktoken`, `pandas`, `safetensors`, `huggingface-hub`, `psutil`.
- `book2`: `tokenizers>=0.21.2`, `sympy>=1.14.0`.
- `dev`: `pypdf`, `pytest`, `ruff`.
- `extra`: `datasets`, `chainlit`, plus **`opentelemetry-sdk<1.30`** to keep
  `import chainlit` working (`traceloop` imports a `LogExporter` removed in newer
  OpenTelemetry SDKs). Re-check that import if the lock raises the SDK again.
- Editable install via `hatchling`, so `import from_scratch_lib` works from any
  directory without `sys.path` hacks.

## Repository map

```text
.agents/roles/          scout author qa integrator debugger prompt contracts
books/                  three read-only PDFs (gitignored)
artifacts/              datasets, fixtures, checkpoints, scratch (gitignored)
artifacts/tmp/<task>/   per-task scratch; delete before finishing
scripts/                inspect_pdf.py nb_tool.py task_ctl.py build_seed.py render_curriculum.py
src/from_scratch_lib/   common.py + book1/ + book2/ promoted modules
tests/                  test_common.py + book1/ + book2/ smoke tests
tasks/meta/             dl_scan.json, book1_scan.json, book2_scan.json, seed_manifest.json
tasks/items/            one JSON manifest per task
tasks/reviews/          QA reports (<task_id>.md)
tasks/requests/         escalations needing Orchestrator/human input
01_learning/ … 11_electives/  M1-M11 notebooks
```

## CLI cheat sheet

```powershell
# PDF inspection (aliases: dl, b1, b2)
uv run python scripts/inspect_pdf.py info  dl --json
uv run python scripts/inspect_pdf.py toc   dl --max-pages 12
uv run python scripts/inspect_pdf.py pages dl --start 32 --end 49
uv run python scripts/inspect_pdf.py search b2 --query "KV cache" --max-hits 20
uv run python scripts/inspect_pdf.py scan-apis b1 --ranges-json R.json --out A.json

# Notebooks (never edit raw .ipynb JSON)
uv run python scripts/nb_tool.py init NB.ipynb --kernel llm-reasoning-lab --overwrite
uv run python scripts/nb_tool.py append-batch NB.ipynb --from-json SPEC.json
uv run python scripts/nb_tool.py replace-cell NB.ipynb --index 7 --from-file cell.md
uv run python scripts/nb_tool.py insert-cell NB.ipynb --index 3 --type code --from-file cell.py
uv run python scripts/nb_tool.py read-outputs NB.ipynb --max-chars 2000
uv run python scripts/nb_tool.py stats NB.ipynb --json
uv run python scripts/nb_tool.py validate NB.ipynb --require-executed
uv run python scripts/nb_tool.py execute NB.ipynb --device cpu --timeout 60

# Task queue (atomic lock)
uv run python scripts/task_ctl.py list --summary
uv run python scripts/task_ctl.py list --ready --json
uv run python scripts/task_ctl.py claim --role author --agent <id> --task-id <task> --json
uv run python scripts/task_ctl.py transition <task> --to review --agent <id> --duration <sec>
uv run python scripts/task_ctl.py heartbeat <task> --agent <id>
uv run python scripts/task_ctl.py reclaim-stale --stale-minutes 45
uv run python scripts/task_ctl.py render-progress

# Course-wide structural check (links, execution, gap-API ownership, no M0 refs)
uv run python scripts/check_course.py --brief
```

## Task lifecycle

```text
queued -> in_progress -> review -> in_review -> ready_to_integrate -> integrating -> done
                 |                      |                               |
                 v                      v                               v
              blocked <-----------------+-------------------------------+
              blocked -> debugging -> queued|blocked
```

- `claim --role author` increments `attempts` and appends `author_history`.
- QA must be fresh: `author_history[-1] != qa_agent`.
- `in_review -> queued` and `integrating -> queued` auto-block once
  `attempts >= max_attempts`.
- `reclaim-stale` reverts claims older than 45 minutes.

## Write-ownership matrix (hard rule)

| Role | May write (exclusively) | Must not edit |
| :--- | :--- | :--- |
| Orchestrator | `.gitignore`, `pyproject.toml`, `uv.lock`, `AGENTS.md`, `STYLE_GUIDE.md`, `INTERFACES.md`, `CURRICULUM.md`, `.agents/roles/*`, `scripts/*`, `src/from_scratch_lib/common.py`, `tests/test_common.py`, seeding/requeue | `books/`, notebook files |
| Scout | `tasks/meta/<book>_scan.json` | everything else |
| Author | only the claimed task's `owned_files` + `artifacts/tmp/<task_id>/*`; escalation in `tasks/requests/<task_id>.md` | `books/`, `__init__.py`, `PROGRESS.md`, `pyproject.toml`, `INTERFACES.md`, `scripts/`, other tasks' files |
| QA | refreshed outputs of the task notebook, `tasks/reviews/<task_id>.md`, escalation request | notebook prose/code, `src/`, `tests/`, `books/`, `PROGRESS.md` |
| Integrator | `src/from_scratch_lib/{book1,book2}/__init__.py`, `PROGRESS.md` (via render), scoped commit, review report on regression | `books/`, notebooks, `pyproject.toml`, `INTERFACES.md` |
| Debugger | diagnostic patch inside `owned_files`, or proposal in `tasks/requests/<task_id>.md` | `books/`, `pyproject.toml`, `INTERFACES.md` |

Package `__init__.py` files are never listed in a task's `owned_files`; the
Integrator owns them.

## Teaching contract (every notebook)

Governing rhythm: **one book passage -> one tiny run -> one literal reading.**
Follow the book's paragraph order in fresh words; cover a passage fully by
adding cycles, never by compressing prose. Phone-first: short paragraphs, no
blockquotes or wide tables or poster slides, code lines <= 60 chars, figures
~5.2 in wide.

Repeat for each idea:

1. **Concept** — markdown in book order, every symbol defined on first use,
   ending with a bolded one-line **So:** sentence. No hard word cap: split a
   long passage into more cycles instead of truncating it.
2. **API micro-lesson** (only when a new API, library call or matplotlib call
   first appears) — two sentences, a 2-6 line toy cell, three lines reading its
   shapes/dtypes. One new API per code cell; never teach an API for the first
   time inside a model-building cell.
3. **Code cell** — one idea; 5-20 lines typical (<= 12 for micro-lessons, 40
   hard ceiling), lines <= 60 chars; print shape/dtype/device of every changed
   tensor; assert beside the claim it checks; unexplained scaffolding lines
   carry a short `# why` comment.
4. **Reading this cell** — markdown immediately after every code cell: quote
   the key executed values inline in backticks (exact, never rounded); use a
   fenced stdout block only if <= 4 lines and <= 44 chars wide. One sentence
   per non-trivial line naming the call and its effect; explain every printed
   number or shape. Figures: explain every new plotting call the first time,
   then axes, expected shape, what the picture shows. Formulas:
   symbol -> variable -> shape map, sub-expression <-> code pairs, a tiny
   hand-trace, and math-vs-code nuances (`dim`, row vs column, `eps`).
5. **Predict first** — one concrete question (2-3 options) about the next
   number, shape or plot; at checkpoints (1-3 per lesson) a safe scratch
   experiment cell (fresh names, seconds on CPU, no upstream mutation) and a
   debrief with the real result.

Proportion rules: never 3+ markdown cells without code; never an API before its
micro-lesson; never a code cell without its reading. Lesson close: 2-sentence
Key Takeaway -> "Try it yourself" starter cell -> <details> hint ladder and
solution -> wrap-up plus relative next-notebook link.

Use the repository skills in `.agents/skills/` by trigger:

- `concept-to-code-bridge`: every formula triplet.
- `tensor-shape-visualizer`: every shape change or differing-shape elementwise op.
- `ml-experiment-generator`: checkpoint and end-of-lesson ablations.
- `socratic-ml-tutor`: graduated hint ladders in exercises.
- `notebook-hygiene-auditor`: run `audit_notebook.py`, `nb_tool.py validate
  --require-executed` and `check_course.py` before committing.

Avoid: feature dumps followed by unrelated code cells; unexplained matplotlib
or scaffolding; "as you can see"; invented outputs; two ideas in one cell;
exercises needing untaught APIs; core explanation hidden in callouts.

## Content rules (guidance)

1. **Books lead, in fresh words.** Each notebook's explanation follows the
   book passage that teaches the lesson (order of ideas, examples, terminology,
   warnings), rewritten in original wording — never copied book text. Books are
   not gospel: verify outdated or doubtful facts online with a fresh agent and
   state the correct thing plainly, without meta labels.
2. **Teach each concept once.** Overlapping books are deduplicated: use the
   best treatment for the concept; fold important appendix material into the
   normal flow. No provenance labels or callout boxes in the prose.
3. **Code re-use follows licenses.** Verbatim reuse is fine for Apache-2.0
   companion code (Raschka books) with notices in `THIRD_PARTY_NOTICES.md` and
   `LICENSES/`. Deep Learning Crash Course has no license file: re-implement its
   code and use its public datasets. No invented outputs: quoted numbers must
   match executed stdout.
4. **Mobile-first formatting.** Short paragraphs, no blockquotes/HTML boxes,
   no wide tables, no poster/slide cards, phone-sized figures (~5.2 in wide),
   lines wrapped near 75 characters. Code is split into small one-idea cells
   with code lines <= 60 characters so nothing needs sideways scrolling.
   Datasets are fetched with short download-and-cache cells rather than huge
   embedded literals.
5. **Colab / Kaggle ready.** Each notebook starts with the install cell
   (`pip install git+https://github.com/SmitSanghvi94/dl-from-scratch-labs@master`
   when `from_scratch_lib` is missing); artifacts resolve to
   `/content/artifacts` or `/kaggle/working/artifacts` via
   `from_scratch_lib.common.get_artifacts_dir`. Internet is allowed for installs
   and public downloads; no Drive dependency.
6. **Author-faithful runtime.** Default to the authors' settings (no 60 s cap);
   `get_device()` picks a GPU when present. `FAST_DEMO` remains an explicit
   opt-in for quick runs. Call `set_seed(123)`, resolve `DEVICE = get_device()`
   and print both. `books/` is read-only and never committed.

The full cell contract and QA rubric are in `STYLE_GUIDE.md` (updated guidance
takes precedence where the two differ).
