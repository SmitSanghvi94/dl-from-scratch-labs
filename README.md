# Three Deep-Learning Books — Notebook Companions

One **self-contained notebook per chapter** for three books, written so the notebook
is enough on its own:

1. **Deep Learning Crash Course** — Volpe, Midtvedt, Pineda, Klein Moberg, Bachimanchi, Pereira, Manzo (No Starch Press, 2026)
2. **Build a Large Language Model (From Scratch)** — Sebastian Raschka (Manning)
3. **Build a Reasoning Model (From Scratch)** — Sebastian Raschka (Manning)

Each chapter notebook carries the chapter's **complete explanation in original prose**
(chapter introduction, same sections, order and depth as the book), **every code listing
from the book, runnable**, the official repository's code examples **merged into the one
chapter notebook** (no duplicate side-notebooks), **exercises with collapsible worked
solutions**, assertion self-checks, and an optional LLM grader for written answers.

> We paraphrase and explain; we never copy the books' text or figures verbatim.
> Code examples come from the books' official repositories
> ([DeepLearningCrashCourse](https://github.com/DeepTrackAI/DeepLearningCrashCourse),
> [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch),
> [reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch))
> and keep their attribution.

## GPU needs at a glance

Every notebook states its own GPU requirement at the very top:

> ### 🖥️ GPU needed: **No** / **Optional** / **Yes**

Meaning of the three values:

| Value | Meaning |
| :--- | :--- |
| **No** | Runs top-to-bottom on a CPU-only runtime (free Colab CPU / Kaggle CPU). No GPU at all is required. |
| **Optional** | Runs on CPU with `FAST_DEMO=True` (reduced samples/iterations), but a GPU (free Colab T4 / Kaggle T4/P100) is recommended for the book-scale run; with a GPU the notebook switches to book settings automatically. |
| **Yes** | The chapter's meaningful run needs a GPU (free T4 or better). Long trainings also get a `cloud/` script for JarvisLabs paid GPUs. |

Values marked `*` in the tables are estimates for chapters not built yet; the notebook
header gives the final requirement when that chapter is authored.

## Tracks

Status legend: ✅ built, executed and verified · 🚧 in progress · 📝 planned.
Cross-book overlaps and "you can skip this" advice live in [`OVERLAPS.md`](OVERLAPS.md).

### 01 — Deep Learning Crash Course (`01_deep_learning_crash_course/`)

| # | Chapter | Notebook | GPU needed | Status |
| :-- | :--- | :--- | :--- | :--- |
| 1 | Building and Training Your First Neural Network | [ch01_first_neural_network.ipynb](01_deep_learning_crash_course/ch01_first_neural_network.ipynb) | **No** | ✅ |
| 2 | Capturing Trends and Recognizing Patterns with Dense Neural Networks | `ch02_dense_networks_regression.ipynb` | No* | 📝 |
| 3 | Processing Images with Convolutional Neural Networks | `ch03_convolutional_neural_networks.ipynb` | Optional* | 📝 |
| 4 | Enhancing, Generating, and Analyzing Data with Autoencoders | `ch04_autoencoders.ipynb` | Optional* | 📝 |
| 5 | Segmenting and Analyzing Images with U-Nets | `ch05_unets.ipynb` | Optional* | 📝 |
| 6 | Training Neural Networks with Self-Supervised Learning | `ch06_self_supervised.ipynb` | Optional* | 📝 |
| 7 | Processing Time Series and Language with Recurrent Neural Networks | `ch07_recurrent_neural_networks.ipynb` | Optional* | 📝 |
| 8 | Processing Language and Classifying Images with Attention and Transformers | `ch08_attention_transformers.ipynb` | Optional* | 📝 |
| 9 | Creating and Transforming Images with Generative Adversarial Networks | `ch09_gans.ipynb` | Optional* | 📝 |
| 10 | Implementing Generative AI with Diffusion Models | `ch10_diffusion.ipynb` | Optional* (T4 recommended) | 📝 |
| 11 | Modeling Molecules and Complex Systems with Graph Neural Networks | `ch11_graph_neural_networks.ipynb` | No* | 📝 |
| 12 | Continuously Improving Performance with Active Learning | `ch12_active_learning.ipynb` | No* | 📝 |
| 13 | Mastering Decision-Making with Deep Reinforcement Learning | `ch13_deep_reinforcement_learning.ipynb` | Optional* | 📝 |
| 14 | Predicting Chaos with Reservoir Computing | `ch14_reservoir_computing.ipynb` | No* | 📝 |
| CC | Companion Examples | `companion_examples.ipynb` | Optional* | 📝 |

### 02 — Build a Large Language Model (From Scratch) (`02_llm_from_scratch/`)

| # | Chapter | Notebook | GPU needed | Status |
| :-- | :--- | :--- | :--- | :--- |
| 1 | Understanding Large Language Models | `ch01_understanding_llms.ipynb` | No* | 📝 |
| 2 | Working with Text Data | `ch02_working_with_text_data.ipynb` | No* | 📝 |
| 3 | Coding Attention Mechanisms | `ch03_attention_mechanisms.ipynb` | No* | 📝 |
| 4 | Implementing a GPT Model from Scratch to Generate Text | `ch04_gpt_model.ipynb` | No* | 📝 |
| 5 | Pretraining on Unlabeled Data | `ch05_pretraining.ipynb` | Optional* (GPU recommended) | 📝 |
| 6 | Fine-Tuning for Classification | `ch06_classification_finetuning.ipynb` | Optional* | 📝 |
| 7 | Fine-Tuning to Follow Instructions | `ch07_instruction_finetuning.ipynb` | Optional* (GPU recommended) | 📝 |
| A | Introduction to PyTorch — **optional if you did DL Crash Course Ch. 1–3** | `appA_pytorch_intro.ipynb` | No* | 📝 |
| D | Adding Bells and Whistles to the Training Loop | `appD_training_loop_bells_whistles.ipynb` | Optional* | 📝 |
| E | Parameter-Efficient Fine-Tuning with LoRA | `appE_lora.ipynb` | Optional* (GPU recommended) | 📝 |

### 03 — Build a Reasoning Model (From Scratch) (`03_reasoning_from_scratch/`)

| # | Chapter | Notebook | GPU needed | Status |
| :-- | :--- | :--- | :--- | :--- |
| 1 | Understanding Reasoning Models | `ch01_understanding_reasoning_models.ipynb` | No* | 📝 |
| 2 | Generating Text with a Pre-trained LLM | `ch02_generating_text.ipynb` | Optional* (GPU recommended) | 📝 |
| 3 | Evaluating Reasoning Models | `ch03_evaluating_reasoning_models.ipynb` | Optional* | 📝 |
| 4 | Improving Reasoning with Inference-Time Scaling | `ch04_inference_time_scaling.ipynb` | Optional* (GPU recommended) | 📝 |
| 5 | Inference-Time Scaling via Self-Refinement | `ch05_self_refinement.ipynb` | Optional* (GPU recommended) | 📝 |
| 6 | Training Reasoning Models with Reinforcement Learning | `ch06_rl_training_reasoning.ipynb` | Yes* | 📝 |
| 7 | Improving GRPO for Reinforcement Learning | `ch07_improving_grpo.ipynb` | Yes* | 📝 |
| 8 | Distilling Reasoning Models for Efficient Reasoning | `ch08_distilling_reasoning_models.ipynb` | Yes* | 📝 |
| C | Qwen3 LLM Source Code | `appC_qwen3_source_code.ipynb` | No* | 📝 |
| D | Using Larger LLMs | `appD_using_larger_llms.ipynb` | Optional* (larger models: GPU) | 📝 |
| E | Batching and Throughput-Oriented Execution | `appE_batching_throughput.ipynb` | Optional* (GPU recommended) | 📝 |
| F | Common Approaches to Model Evaluation | `appF_model_evaluation.ipynb` | Optional* | 📝 |
| G | Building a Chat Interface | `appG_chat_interface.ipynb` | No* | 📝 |

## How to open a notebook

**Google Colab (repo is private)**

1. Open <https://colab.research.google.com> → **File → Open notebook → GitHub**.
2. Tick **Include private repos** and authorise GitHub for your account.
3. Pick this repo and the chapter notebook, then `Runtime → Run all`.
   (Check the notebook's GPU line first — CPU runtime is enough for "GPU needed: No".)

Once the repo is public, one-click Colab badges can be added to the tables above.

**Kaggle**: `File → Import Notebook → GitHub` (or upload the `.ipynb`), optionally
pick a GPU under `Settings → Accelerator`, then `Run all`. Secrets live under
`Add-ons → Secrets` (see the grader section).

**Locally**: `uv sync` at the repo root, then choose the `python3` kernel in
JupyterLab. Every notebook also installs anything missing with `pip` on first run
when opened on Colab/Kaggle.

## Notebook conventions

- **GPU line at the top**: every notebook starts with `🖥️ GPU needed: No / Optional / Yes`
  and one sentence on what a GPU changes in that chapter.
- **Self-contained**: no dependency on a local package or on files hosted in this
  repo. Data needed by a chapter is either embedded (tiny CSV fixtures) or fetched
  from public sources (the books' public repos, torchvision, HuggingFace, tiktoken).
- **`FAST_DEMO`**: defined once at the top of each notebook.
  `FAST_DEMO = not torch.cuda.is_available()` → a quick CPU smoke run on CPU-only
  machines, book-scale settings when a GPU is present. Override it explicitly for
  a <5 min run or a forced full run.
- **`🔧 Gap fix`** — things no book covers but the notebook needs: environment
  setup, Colab/Kaggle differences, library-version drift, merging official repo
  notebooks that shadow names. Reserved strictly for non-book material.
- **`➕ Beyond the book`** — bonus material from the official repos or context a
  book assumes, kept separate from the book-faithful spine.
- **`📚 Go deeper`** — cross-book references (see [`OVERLAPS.md`](OVERLAPS.md)).
- **Run status** — a short note in each notebook header saying what was executed
  and verified (on this CPU-only authoring machine) and what is left for a GPU run.
- **Exercises** — each has a collapsed `<details>` solution. At the end, an
  assertion cell sanity-checks the chapter's key results. An optional LLM grader
  cell sends your `MY_ANSWERS` + rubric to an LLM through an OpenAI-compatible API:
  **JarvisLabs Token Factory** (`JARVISLABS_API_KEY`, `https://models.jarvislabs.net/v1`,
  default `deepseek-v4.1-flash-1214`) → **OpenCode Go** (`OPENCODE_API_KEY`,
  `https://opencode.ai/zen/go/v1`, model auto-picked from `/models`) → fallback:
  prints a copy-paste prompt for Colab's built-in Gemini chat panel. Keys go in
  Colab Secrets, Kaggle Secrets or environment variables — never in the notebook.

## Layout

```text
01_deep_learning_crash_course/   # Track 1: Deep Learning Crash Course (built first)
02_llm_from_scratch/             # Track 2: Build a Large Language Model (From Scratch)
03_reasoning_from_scratch/       # Track 3: Build a Reasoning Model (From Scratch)
cloud/                           # standalone .py scripts for long GPU runs (JarvisLabs) — added as chapters need them
archive/legacy_course/           # frozen, still-runnable snapshot of the original M1-M11 course
scripts/                         # authoring only: inspect_pdf.py (read books/), nb_tool.py
books/                           # the three PDFs — read-only, gitignored
OVERLAPS.md                      # cross-book overlap matrix + skip advice
```

`archive/legacy_course/ARCHIVE_NOTE.md` explains how to run the archived course.
`books/` never leaves your machine.
