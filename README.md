# Deep Learning → Modern LLM Lab

A fundamentals-first, project-based deep learning course delivered as **executed,
verified Jupyter notebooks**. It starts at zero PyTorch knowledge — and introduces
PyTorch just in time, inside the lessons that need it — then teaches the
mechanics of learning and the major architectures (MLPs, CNNs, autoencoders, RNNs,
transformers, GANs, diffusion), and ends with modern LLM internals, reasoning models,
RLVR/GRPO, distillation, and deployment.

Three books in `books/` are used as references — not as a table of contents:

1. *Deep Learning Crash Course* (fundamentals and hands-on projects)
2. *Build a Large Language Model (From Scratch)* (LLM architecture and training)
3. *Build a Reasoning Model (From Scratch)* (reasoning, RLVR, distillation)

Explanations follow the three books closely — in the books' order, with their
examples and voice — written in fresh wording. Code examples from the
open-source companion repositories are reused where their licenses allow
(see `THIRD_PARTY_NOTICES.md` and `LICENSES/`); everything else is written for
this course.

## Quick start

```powershell
uv sync --all-groups
uv run jupyter lab
```

Open the kernel **Python (llm-reasoning-lab)** and start at
`01_learning/m01_01_neuron_classification.ipynb`.

## Run in Colab / Kaggle

Notebooks are self-contained: the first setup cell installs the course helper
package from this repository and the artifacts folder is redirected to
`/content/artifacts` (Colab) or `/kaggle/working/artifacts` (Kaggle). On
Kaggle, switch **Internet** on in the notebook settings so the install cell can
run. Formatting is mobile-first (short paragraphs, no wide tables or poster
slides, phone-sized figures).

| Lesson | Open in Colab |
| :--- | :--- |
| 1.1 A Single Neuron That Classifies | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SmitSanghvi94/dl-from-scratch-labs/blob/master/01_learning/m01_01_neuron_classification.ipynb) |

Badges for the remaining notebooks are added as each one is rewritten to the
same Colab-ready, book-parallel format.

You do not need prior PyTorch experience: M1.1 begins with tensors, computation
graphs, and autograd, and builds a first neuron from them. Every later API is
introduced at first use (see **New PyTorch features unlocked here** at the top of
each notebook).

## Presentation view (RISE)

Every notebook carries dark Catppuccin-style visual slides (a notebook roadmap,
a slide per lesson, and a module mental model in the first lesson of each module)
plus RISE `slideshow` metadata. After `uv sync --all-groups`, open a notebook in
JupyterLab and press **Ctrl+R** (or run **Start Presentation** from the command
palette) to present it. Setup/style cells are skipped, lesson openers are slides,
and the lesson content appears as vertical sub-slides; press **Ctrl+R** again to
return to the notebook editor. The helper is in `src/from_scratch_lib/slides.py`.

## The course

| Module | Theme |
| :--- | :--- |
| M1 | Learning from data + just-in-time PyTorch: tensors/autograd → neuron → MLP → multiclass → regression → batches/splits → checkpoints |
| M2 | Training deep networks: optimizers, regularization, normalization, schedules, debugging |
| M3 | Convolutional vision: convolutions, CNNs, augmentation, transfer learning |
| M4 | Representation learning: autoencoders, VAEs, U-Nets, self-supervised |
| M5 | Sequences: RNN/LSTM, seq2seq, attention |
| M6 | Transformers and modern LLM architectures: self-attention, GPT, ViT, Qwen3 |
| M7 | LLM pipeline: tokenization, pretraining, decoding, GPT-2 weights, instruction tuning, LoRA |
| M8 | Generative models: GANs, diffusion, text-to-image |
| M9 | RL and reasoning: Q-learning, DQN, verifiers, inference scaling, GRPO, distillation |
| M10 | Deployment: KV cache, `torch.compile`, batching, chat UI, capstone |
| M11 | Electives: graph neural networks, active learning, reservoir computing |

The full task list, dependencies, waves, and the single-owner API matrix are in
[CURRICULUM.md](CURRICULUM.md).

## Where things live

| File | Purpose |
| :--- | :--- |
| `AGENTS.md` | Onboarding: environment, source aliases, ownership, CLI cheat sheet |
| `STYLE_GUIDE.md` | Enki cell rhythm, depth floors, 10-point QA rubric |
| `CURRICULUM.md` | Module map, waves, gap-API matrix, promoted library |
| `INTERFACES.md` | Signatures and tensor shapes for promoted modules |
| `PROGRESS.md` | Generated status board (never edited by hand) |
| `tasks/` | Atomically locked task queue, manifests, reviews |
| `src/from_scratch_lib/` | Tested components promoted out of the notebooks |
| `scripts/` | Bounded PDF reader, notebook builder/runner, queue controller |

## Reproducing the plan

```powershell
uv run python scripts/build_seed.py
uv run python scripts/task_ctl.py seed --from-json tasks/meta/seed_manifest.json --reset --preserve-done
uv run python scripts/render_curriculum.py
uv run python scripts/task_ctl.py render-progress
uv run python scripts/check_course.py --brief
```
