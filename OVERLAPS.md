# Cross-book overlaps and reading advice

There are three tracks in this repository, one per book. They **overlap in places**, mainly
between *Deep Learning Crash Course* (DLCC) and the two Raschka books. This page maps the
overlaps so you can decide what to skip, skim, or read twice.

Rules of thumb:

- **DLCC is the foundation.** It teaches PyTorch from first principles (DLCC Ch. 1–3) and then
  covers classic deep-learning topics. Do it first, in order, unless a chapter is purely
  optional for your goal.
- **Raschka Book 1 (LLM From Scratch)** assumes PyTorch basics — DLCC Ch. 1–3 replace its
  Appendix A.
- **Raschka Book 2 (Reasoning From Scratch)** assumes an LLM you can run and (for Ch. 6–8)
  basic RL. DLCC Ch. 13 gives you the RL intuition; Book 1 gives you the LLM.
- "📚 Go deeper" callouts inside each notebook point to the exact overlapping chapter.

> Status: the matrix below covers all three books' tables of contents. Notebooks are built
> track-by-track (DLCC first); entries will be refined with page/section links as the
> corresponding notebooks are authored.

## Quick matrix

| DLCC chapter | Overlaps with | Recommendation |
| :--- | :--- | :--- |
| Ch. 1 — First neural network (neuron → MLP → MNIST) | Book 1 App. A (PyTorch intro); Book 1 Ch. 1–2 (background only) | Do DLCC Ch. 1 fully. Afterwards **skip Book 1 App. A** (perhaps skim it as a reference for `nn.Module`/DataLoader names). |
| Ch. 2 — Dense networks for regression | — | No overlap; DLCC-only. |
| Ch. 3 — CNNs | — (Book 1 has no CNNs) | DLCC-only. Bridges to Book 2 App. G if you build an image chat UI. |
| Ch. 4 — Autoencoders / VAEs | — | DLCC-only. |
| Ch. 5 — U-Nets | — | DLCC-only. |
| Ch. 6 — Self-supervised learning | — | DLCC-only. |
| Ch. 7 — RNN / GRU / LSTM | Book 1 Ch. 1 (why LLMs moved past RNNs) — mention only | Do DLCC Ch. 7 for sequence intuition; **no need to revisit** when reading Book 1. |
| Ch. 8 — Attention and Transformers | **Book 1 Ch. 3 (Coding attention mechanisms)**; Book 1 Ch. 4 (GPT architecture) | **Largest overlap.** DLCC Ch. 8 gives attention + transformer + ViT at the "understand and use" level; Book 1 Ch. 3–4 rebuilds causal self-attention and GPT from scratch with far more depth. If you have done DLCC Ch. 8, you can read Book 1 Ch. 3 fast (focus on the causal mask, dropout, multi-head weight splitting). If your goal is LLMs, treat Book 1 Ch. 3–4 as the deeper treatment and keep DLCC Ch. 8 for the NLP/ViT breadth. |
| Ch. 9 — GANs | — | DLCC-only. |
| Ch. 10 — Diffusion | — | DLCC-only. |
| Ch. 11 — Graph neural networks | — | DLCC-only. |
| Ch. 12 — Active learning | — | DLCC-only. |
| Ch. 13 — Deep reinforcement learning (Q-learning, DQN) | Book 2 Ch. 6–7 (RL for LLM reasoning: RLVR/GRPO) — concepts only | DLCC Ch. 13 gives **RL foundations** (agent, reward, value/Q, exploration, deep Q-networks). Book 2 Ch. 6–7 uses **policy-gradient** methods (GRPO) on LLMs, which DLCC does not cover. If RL is new to you, do DLCC Ch. 13 first; if you only want reasoning models, you can go straight to Book 2 Ch. 6 and come back to Ch. 13 for vocabulary. |
| Ch. 14 — Reservoir computing | — | DLCC-only. |
| Companion examples | — | Optional extras; no Raschka overlap. |

## Reverse direction — Raschka books → DLCC

| Raschka chapter | Prerequisite / deeper background in DLCC | Advice |
| :--- | :--- | :--- |
| Book 1 App. A — Introduction to PyTorch | DLCC Ch. 1–3 (tensors, autograd, training loop, `nn.Module`) | Marked **skippable** in this repo after DLCC Ch. 1–3; kept as an optional quick reference notebook. |
| Book 1 Ch. 1 — Understanding LLMs | DLCC Ch. 8 (attention/transformers) gives the conceptual picture | Not strictly required; DLCC Ch. 8 makes Book 1 Ch. 3–4 land faster. |
| Book 1 Ch. 2 — Working with text data | DLCC Ch. 7 (language/tokens), Ch. 8 (embeddings/attention) | Useful background; Book 1 covers tokenization/embeddings in far more depth. |
| Book 1 Ch. 3–4 — Attention / GPT | DLCC Ch. 8 (attention, transformers) | Overlap — read Book 1 for depth, DLCC Ch. 8 for the wider view. |
| Book 1 Ch. 5–7, App. D–E — pretraining, classification, instruction tuning, LoRA | DLCC Ch. 1–3 (training basics) | No overlap; Book 1 only. |
| Book 2 Ch. 1–5 — reasoning models, generation, evaluation, inference-time scaling | Book 1 Ch. 3–5 (you need the GPT/LLM pipeline) | Do Book 1 first. DLCC has no equivalent. |
| Book 2 Ch. 6–7 — RL and GRPO | DLCC Ch. 13 (RL foundations) | See the DLCC Ch. 13 row above. |
| Book 2 Ch. 8 — Distillation | — | Book 2 only. |

## Gaps none of the books cover

These are handled inside notebooks with **`🔧 Gap fix`** callouts (never silently mixed into the
book narrative):

- Running on Google Colab / Kaggle / a GPU box (package installs, device detection, secret
  handling, free-tier limits, JarvisLabs long runs).
- Library-version drift since the books were printed (e.g. newer PyTorch versions removing
  APIs that older helper libraries still import).
- Merging the official repo's separate notebooks into one chapter notebook (e.g. Python
  built-in `sum` being shadowed by a NumPy import across code examples).
- Short "what is this for" prerequisites a book assumes the reader already knows.
