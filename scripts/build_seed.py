#!/usr/bin/env python
"""Generate ``tasks/meta/seed_manifest.json`` for the fundamentals-first course.

The course is **not** a transcription of any book's table of contents.  It is a
learning path:

    M1  Learning from data (tensors, autograd, neurons -> MLPs -> regression).
        PyTorch is introduced just in time inside the first lesson that needs it;
        there is no standalone PyTorch-fundamentals module.
    M2  Training deep networks effectively
    M3  Convolutional vision
    M4  Representation learning (AE/VAE, U-Net, SSL)
    M5  Sequence models and attention
    M6  Transformers and modern LLM architectures (GPT, Qwen3)
    M7  The LLM pipeline (tokens -> pretraining -> fine-tuning -> LoRA)
    M8  Generative models (GANs, diffusion)
    M9  Reinforcement learning and reasoning models (RLVR/GRPO, distillation)
    M10 Efficient inference and deployment
    M11 Electives (graphs, active learning, reservoir computing)

Sources are references, not scripts: ``dl`` = Deep Learning Crash Course,
``b1`` = Build a Large Language Model, ``b2`` = Build a Reasoning Model.  Each
task names a primary page range plus optional supplementary references.

Run:
    uv run python scripts/build_seed.py
    uv run python scripts/task_ctl.py seed --from-json tasks/meta/seed_manifest.json \
        --reset --preserve-done
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "tasks" / "meta" / "seed_manifest.json"


def _find_book(fragment: str) -> str:
    entries = [entry.name for entry in os.scandir(REPO_ROOT / "books")]
    matches = [name for name in entries if fragment.lower() in name.lower()]
    if len(matches) != 1:
        raise SystemExit(f"Expected exactly one book matching {fragment!r}, got {matches}")
    return matches[0]


BOOK1_NAME = "Build a Large Language Model (From Scratch).pdf"
BOOK2_NAME = "Build a Reasoning Model (From Scratch).pdf"
DL_NAME = _find_book("Deep Learning Crash Course")

PDF = {
    "book1": f"books/{BOOK1_NAME}",
    "book2": f"books/{BOOK2_NAME}",
    "dl": f"books/{DL_NAME}",
}
OFFSET = {"book1": 22, "book2": 25, "dl": 30}

TASKS: list[dict] = []


def T(
    task_id: str,
    title: str,
    module: str,
    book: str,
    pages: tuple[int, int],
    notebook: str,
    lessons: list[str],
    *,
    deps: tuple[str, ...] = (),
    owned: tuple[str, ...] = (),
    refs: tuple[str, ...] = (),
    promo: str | None = None,
    test: str | None = None,
    fast: bool = False,
    priority: int = 50,
    extra_refs: tuple[tuple[str, int, int, str], ...] = (),
) -> None:
    start, end = pages
    offset = OFFSET[book]
    if start < 1 or start > end:
        raise SystemExit(f"{task_id}: invalid page range {start}-{end}")
    if start - offset < 1:
        raise SystemExit(f"{task_id}: page {start} is front matter for {book}")
    owned_files = [notebook]
    if promo:
        owned_files.append(promo)
    if test:
        owned_files.append(test)
    TASKS.append(
        {
            "id": task_id,
            "title": title,
            "module": module,
            "part": "course",
            "book": book,
            "priority": priority,
            "pdf_path": PDF[book],
            "page_start": start,
            "page_end": end,
            "printed_pages": f"{start - offset}-{end - offset}",
            "source_refs": [
                {
                    "book": ref_book,
                    "pdf_path": PDF[ref_book],
                    "page_start": ref_start,
                    "page_end": ref_end,
                    "note": note,
                }
                for ref_book, ref_start, ref_end, note in extra_refs
            ],
            "notebook_path": notebook,
            "owned_files": owned_files,
            "promoted_module": promo,
            "test_file": test,
            "owned_gap_apis": list(owned),
            "referenced_gap_apis": list(refs),
            "required_lessons": lessons,
            "requires_fast_demo": fast,
            "depends_on": list(deps),
        }
    )


# ===========================================================================
# M1 -- Learning from data (PyTorch is taught just in time; no M0 primer)
# ===========================================================================
D1 = "01_learning"
T(
    "m01_01_neuron_classification", "M1.1 A Single Neuron That Classifies", "M1", "dl",
    (32, 49), f"{D1}/m01_01_neuron_classification.ipynb",
    [
        "1.0 Tensors, computation graphs, and gradients",
        "1.1 A neuron as a weighted vote",
        "1.2 From logits to probabilities with the sigmoid",
        "1.3 Loss, gradients, and the first learning step",
        "1.4 Activation functions and decision boundaries",
    ],
    deps=(),
    owned=(
        "torch.tensor", "torch.zeros", "torch.randn", "torch.arange", ".view",
        ".reshape", ".matmul", ".sum", ".mean", ".long", "requires_grad",
        ".backward", ".grad", "torch.no_grad", ".detach", "nn.Linear",
        "torch.optim.SGD", ".zero_grad", ".step", ".parameters", ".numel",
        "torch.sigmoid", "F.binary_cross_entropy", "logits", "decision boundary",
    ),
    refs=(),
    priority=10,
)
T(
    "m01_02_mlp_multiclass", "M1.2 Hidden Layers and Multiclass Classification", "M1", "dl",
    (50, 80), f"{D1}/m01_02_mlp_multiclass.ipynb",
    [
        "1.5 Stacking neurons into a multilayer perceptron",
        "1.6 Why nonlinear activations matter",
        "1.7 Softmax and cross-entropy for many classes",
        "1.8 Training an MLP on handwritten digits",
    ],
    deps=("m01_01_neuron_classification",),
    owned=(
        "torch.argmax", "softmax classification", "hidden layers", "nonlinear activation",
        "nn.Sequential", "nn.ReLU", "Dataset", "DataLoader", ".train", ".eval",
        ".to(device)",
    ),
    refs=("torch.tensor", "nn.Linear", ".parameters", ".numel"),
    priority=11,
)
T(
    "m01_03_regression_batches", "M1.3 Regression, Batches, and Data Splits", "M1", "dl",
    (82, 124), f"{D1}/m01_03_regression_batches.ipynb",
    [
        "2.1 Regression with a single neuron",
        "2.2 Nonlinear regression with hidden layers",
        "2.3 Mini-batches and stochastic gradient descent",
        "2.4 Train, validation, and test splits",
    ],
    deps=("m01_01_neuron_classification", "m01_02_mlp_multiclass"),
    owned=(
        "F.mse_loss", "nn.MSELoss", "mini-batches", "train/validation/test split",
        "state_dict", "load_state_dict", "torch.save", "torch.load",
    ),
    refs=("torch.optim.SGD", ".backward", "DataLoader"),
    priority=12,
)

# ===========================================================================
# M2 -- Training deep networks effectively
# ===========================================================================
D2 = "02_training"
T(
    "m02_01_optimizers", "M2.1 Optimizers: From SGD to AdamW", "M2", "dl",
    (95, 108), f"{D2}/m02_01_optimizers.ipynb",
    [
        "2.5 SGD, momentum, and the optimizer landscape",
        "2.6 RMSProp and adaptive learning rates",
        "2.7 Adam and AdamW: decoupled weight decay",
        "2.8 Choosing and tuning a learning rate",
    ],
    deps=("m01_03_regression_batches",),
    owned=("torch.optim.Adam", "torch.optim.AdamW", "torch.optim.RMSprop", "momentum"),
    refs=(".zero_grad", ".backward", ".step"),
    extra_refs=(("book1", 335, 343, "warmup, cosine decay, gradient clipping"),),
    priority=15,
)
T(
    "m02_02_regularization", "M2.2 Regularization and Generalization", "M2", "dl",
    (103, 124), f"{D2}/m02_02_regularization.ipynb",
    [
        "2.9 Overfitting, underfitting, and the generalization gap",
        "2.10 Weight decay and dropout",
        "2.11 Early stopping and model selection",
        "2.12 Data augmentation as regularization",
    ],
    deps=("m02_01_optimizers",),
    owned=("overfitting", "early stopping", "data augmentation", "weight decay",
           "nn.Dropout"),
    refs=("train/validation/test split", "torch.optim.AdamW"),
    priority=16,
)
T(
    "m02_03_normalization_init", "M2.3 Normalization, Initialization, and Residuals", "M2",
    "book1", (121, 138), f"{D2}/m02_03_normalization_init.ipynb",
    [
        "2.13 Why deep networks are hard to train",
        "2.14 BatchNorm and LayerNorm",
        "2.15 Initialization: keeping variance alive",
        "2.16 Residual connections and gradient highways",
    ],
    deps=("m02_01_optimizers",),
    owned=("nn.BatchNorm2d", "nn.Module", "torch.nn.init", "residual connections",
           "nn.LayerNorm"),
    refs=("nn.Linear", "nn.ReLU"),
    promo="src/from_scratch_lib/book1/modules.py",
    test="tests/book1/test_modules.py",
    extra_refs=(("dl", 130, 139, "PyTorch network implementation details"),),
    priority=17,
)
T(
    "m02_04_schedules_debugging", "M2.4 Learning-Rate Schedules and Debugging", "M2",
    "book1", (335, 343), f"{D2}/m02_04_schedules_debugging.ipynb",
    [
        "2.17 Learning-rate warmup",
        "2.18 Cosine decay and schedules",
        "2.19 Gradient clipping and a training-debug checklist",
    ],
    deps=("m02_01_optimizers",),
    owned=("optimizer.param_groups", "clip_grad_norm_", "learning-rate warmup", "cosine decay"),
    refs=("torch.optim.AdamW", ".step"),
    promo="src/from_scratch_lib/book1/schedules.py",
    test="tests/book1/test_schedules.py",
    fast=True,
    priority=18,
)

# ===========================================================================
# M3 -- Convolutional vision
# ===========================================================================
D3 = "03_vision"
T(
    "m03_01_convolutions", "M3.1 Convolutions and Feature Maps", "M3", "dl",
    (126, 139), f"{D3}/m03_01_convolutions.ipynb",
    [
        "3.1 Convolution as a sliding feature detector",
        "3.2 Padding, stride, and output shapes",
        "3.3 Channels, kernels, and pooling",
        "3.4 Building a convolutional block",
    ],
    deps=("m01_02_mlp_multiclass",),
    owned=("nn.Conv2d", "F.conv2d", "nn.MaxPool2d", "stride and padding"),
    refs=("nn.Module", "torch.randn"),
    priority=20,
)
T(
    "m03_02_cnn_classification", "M3.2 Training a CNN on Real Images", "M3", "dl",
    (140, 174), f"{D3}/m03_02_cnn_classification.ipynb",
    [
        "3.5 Preparing an image dataset",
        "3.6 Training a CNN classifier",
        "3.7 Data augmentation for vision",
        "3.8 Reading a confusion matrix and per-class metrics",
    ],
    deps=("m03_01_convolutions", "m02_02_regularization"),
    owned=("torchvision.transforms", "image dataset pipeline", "nn.AdaptiveAvgPool2d"),
    refs=("nn.Conv2d", "DataLoader", "data augmentation"),
    priority=21,
)
T(
    "m03_03_transfer_learning", "M3.3 Transfer Learning and Visual Interpretability", "M3",
    "dl", (175, 196), f"{D3}/m03_03_transfer_learning.ipynb",
    [
        "3.9 Transfer learning: reuse before retrain",
        "3.10 Feature extraction versus fine-tuning",
        "3.11 DeepDream: visualizing what a network sees",
        "3.12 Neural style transfer",
    ],
    deps=("m03_02_cnn_classification",),
    owned=("torchvision.models", "feature extraction", "Gram matrix"),
    refs=("nn.Conv2d", "requires_grad"),
    priority=22,
)

# ===========================================================================
# M4 -- Representation learning
# ===========================================================================
D4 = "04_representation"
T(
    "m04_01_autoencoders_vaes", "M4.1 Autoencoders and Variational Autoencoders", "M4", "dl",
    (198, 224), f"{D4}/m04_01_autoencoders_vaes.ipynb",
    [
        "4.1 Encoder-decoder architectures and bottlenecks",
        "4.2 Denoising autoencoders",
        "4.3 Variational autoencoders: a probabilistic latent space",
        "4.4 Generating and interpolating with a VAE",
    ],
    deps=("m03_02_cnn_classification",),
    owned=("nn.ConvTranspose2d", "reconstruction loss", "reparameterization trick",
           "VAE KL loss", "torch.randn_like"),
    refs=("nn.Conv2d",),
    priority=25,
)
T(
    "m04_02_unet_segmentation", "M4.2 U-Nets and Semantic Segmentation", "M4", "dl",
    (241, 280), f"{D4}/m04_02_unet_segmentation.ipynb",
    [
        "4.5 Semantic segmentation with U-Nets",
        "4.6 Skip connections and multi-scale features",
        "4.7 Segmentation losses and IoU",
        "4.8 Counting objects from segmentation masks",
    ],
    deps=("m04_01_autoencoders_vaes",),
    owned=("F.interpolate", "skip connections", "IoU metric"),
    refs=("nn.Conv2d", "nn.ConvTranspose2d"),
    priority=26,
)
T(
    "m04_03_self_supervised", "M4.3 Self-Supervised Representation Learning", "M4", "dl",
    (282, 308), f"{D4}/m04_03_self_supervised.ipynb",
    [
        "4.9 Self-supervised learning without labels",
        "4.10 Pretext tasks and representation quality",
        "4.11 Localizing particles with LodeSTAR-style training",
    ],
    deps=("m03_02_cnn_classification",),
    owned=("pretext task", "contrastive loss"),
    refs=("nn.Conv2d", "DataLoader"),
    priority=27,
)
T(
    "m04_04_wae_anomaly_detection", "M4.4 Wasserstein Autoencoders and Anomaly Detection", "M4", "dl",
    (218, 238), f"{D4}/m04_04_wae_anomaly_detection.ipynb",
    [
        "4.12 Wasserstein autoencoders and MMD matching",
        "4.13 Preparing time-series ECG heartbeat data",
        "4.14 Reconstruction-error thresholding and ROC curves",
        "4.15 Latent-space nearest-neighbor anomaly scoring",
    ],
    deps=("m04_01_autoencoders_vaes",),
    owned=("Wasserstein autoencoder", "anomaly score thresholding"),
    refs=("reconstruction loss", "nn.Conv2d"),
    fast=True,
    priority=28,
)

# ===========================================================================
# M5 -- Sequence models and attention
# ===========================================================================
D5 = "05_sequences"
T(
    "m05_01_rnn_sequences", "M5.1 Recurrent Networks for Sequences", "M5", "dl",
    (309, 328), f"{D5}/m05_01_rnn_sequences.ipynb",
    [
        "5.1 Recurrence: sharing weights across time",
        "5.2 Backpropagation through time",
        "5.3 Batching variable-length sequences",
        "5.4 Forecasting a time series with an RNN",
    ],
    deps=("m01_03_regression_batches", "m01_02_mlp_multiclass"),
    owned=("nn.RNN", "backpropagation through time", "sequence padding"),
    refs=("nn.Linear", ".backward"),
    priority=30,
)
T(
    "m05_02_lstm_seq2seq", "M5.2 LSTM Gates and Sequence-to-Sequence Models", "M5", "dl",
    (329, 354), f"{D5}/m05_02_lstm_seq2seq.ipynb",
    [
        "5.5 Vanishing and exploding gradients in RNNs",
        "5.6 LSTM and GRU gates",
        "5.7 Sequence-to-sequence translation",
        "5.8 Teacher forcing and inference-time decoding",
    ],
    deps=("m05_01_rnn_sequences",),
    owned=("nn.LSTM", "nn.GRU", "teacher forcing"),
    refs=("nn.RNN", "nn.Embedding"),
    priority=31,
)
T(
    "m05_03_attention_alignment", "M5.3 Attention and Alignment", "M5", "dl",
    (356, 371), f"{D5}/m05_03_attention_alignment.ipynb",
    [
        "5.9 Attention as a soft lookup",
        "5.10 Alignment scores and context vectors",
        "5.11 Attention for machine translation",
    ],
    deps=("m05_02_lstm_seq2seq",),
    owned=("attention alignment", "context vector", ".softmax"),
    refs=("nn.Linear",),
    priority=32,
)

# ===========================================================================
# M6 -- Transformers and modern LLM architectures
# ===========================================================================
D6 = "06_transformers"
T(
    "m06_01_self_attention", "M6.1 Self-Attention and Multi-Head Attention", "M6",
    "book1", (72, 113), f"{D6}/m06_01_self_attention.ipynb",
    [
        "6.1 Why attention replaced recurrence",
        "6.2 Queries, keys, values, and scaled dot products",
        "6.3 Causal masking: hiding the future",
        "6.4 Multi-head attention",
    ],
    deps=("m05_03_attention_alignment", "m01_01_neuron_classification"),
    owned=(
        "torch.tril", "register_buffer", "4D attention transpose",
        ".contiguous", "scaled dot-product attention", "masked_fill",
    ),
    refs=("nn.Linear", ".softmax", "nn.Dropout"),
    promo="src/from_scratch_lib/book1/attention.py",
    test="tests/book1/test_attention.py",
    extra_refs=(("dl", 356, 365, "attention intuition and alignment"),),
    priority=35,
)
T(
    "m06_02_transformer_block", "M6.2 The Transformer Block and Encoder-Decoders", "M6",
    "book1", (114, 149), f"{D6}/m06_02_transformer_block.ipynb",
    [
        "6.5 The transformer block",
        "6.6 Positional encodings",
        "6.7 Encoder-decoder transformers",
        "6.8 Training a transformer for sentiment analysis",
    ],
    deps=("m06_01_self_attention",),
    owned=("nn.TransformerEncoderLayer", "positional encoding", "encoder-decoder transformer"),
    refs=("nn.Dropout", "nn.LayerNorm", "residual connections"),
    promo="src/from_scratch_lib/book1/transformer.py",
    test="tests/book1/test_transformer.py",
    extra_refs=(("dl", 372, 387, "sentiment transformer project"),),
    priority=36,
)
T(
    "m06_03_vision_transformer", "M6.3 Vision Transformers", "M6", "dl",
    (388, 402), f"{D6}/m06_03_vision_transformer.ipynb",
    [
        "6.9 Images as sequences of patches",
        "6.10 The class token and ViT training",
        "6.11 Comparing CNNs and ViTs",
    ],
    deps=("m03_02_cnn_classification", "m06_02_transformer_block"),
    owned=("patch embedding", "class token"),
    refs=("nn.Conv2d", "nn.TransformerEncoderLayer"),
    priority=37,
)
T(
    "m06_04_gpt_architecture", "M6.4 Decoder-Only GPT", "M6", "book1",
    (139, 172), f"{D6}/m06_04_gpt_architecture.ipynb",
    [
        "6.12 Decoder-only GPT: architecture and shapes",
        "6.13 Token and positional embeddings",
        "6.14 Weight tying and parameter budgeting",
        "6.15 Generating text from an untrained GPT",
    ],
    deps=("m06_02_transformer_block", "m07_01_tokenization"),
    owned=("nn.ModuleList", "weight tying", ".unsqueeze(0)", ".tolist()"),
    refs=("nn.Embedding", "torch.argmax"),
    promo="src/from_scratch_lib/book1/gpt.py",
    test="tests/book1/test_gpt.py",
    priority=38,
)
T(
    "m06_05_qwen3_primitives", "M6.5 Modern LLM Blocks: Qwen3 Primitives", "M6",
    "book2", (361, 377), f"{D6}/m06_05_qwen3_primitives.ipynb",
    [
        "6.16 RMSNorm",
        "6.17 SwiGLU feed-forward blocks",
        "6.18 Rotary position embeddings",
        "6.19 Grouped-query attention and QK-Norm",
    ],
    deps=("m06_04_gpt_architecture",),
    owned=(
        "RMSNorm", "RoPE", "SwiGLU", "GQA", "QK-Norm", "repeat_interleave",
        "torch.cos", "torch.sin",
    ),
    refs=("nn.Linear", ".contiguous"),
    promo="src/from_scratch_lib/book2/qwen3_layers.py",
    test="tests/book2/test_qwen3_layers.py",
    priority=39,
)
T(
    "m06_06_qwen3_model", "M6.6 Assembling and Running a Qwen3 Model", "M6",
    "book2", (378, 382), f"{D6}/m06_06_qwen3_model.ipynb",
    [
        "6.20 Assembling Qwen3",
        "6.21 Parameter counting and shape checks",
        "6.22 Loading and running a Qwen3 checkpoint",
    ],
    deps=("m06_05_qwen3_primitives",),
    owned=("tie embeddings", "qwen3 model", "safetensors.torch"),
    refs=("RMSNorm", "GQA", "SwiGLU"),
    promo="src/from_scratch_lib/book2/qwen3_model.py",
    test="tests/book2/test_qwen3_model.py",
    fast=True,
    priority=40,
)

# ===========================================================================
# M7 -- The LLM pipeline
# ===========================================================================
D7 = "07_llm_pipeline"
T(
    "m07_01_tokenization", "M7.1 Tokens, Byte Pair Encoding, and Chat Templates", "M7",
    "book1", (39, 56), f"{D7}/m07_01_tokenization.ipynb",
    [
        "7.1 Tokens, vocabularies, and byte pair encoding",
        "7.2 A hand-built tokenizer",
        "7.3 Special tokens and chat templates",
        "7.4 Tokenizing a real corpus with tiktoken",
    ],
    deps=("m01_01_neuron_classification",),
    owned=("tiktoken", "BPE vocabulary", "special tokens"),
    refs=("torch.tensor", ".long"),
    promo="src/from_scratch_lib/book1/tokenizer.py",
    test="tests/book1/test_tokenizer.py",
    fast=True,
    priority=10,
)
T(
    "m07_02_dataset_embeddings", "M7.2 Sliding Windows, Embeddings, and Positions", "M7",
    "book1", (57, 71), f"{D7}/m07_02_dataset_embeddings.ipynb",
    [
        "7.5 Sliding-window datasets",
        "7.6 Embedding lookup tables",
        "7.7 Positional embeddings and batched inputs",
    ],
    deps=("m07_01_tokenization", "m01_02_mlp_multiclass"),
    owned=("nn.Embedding", "implicit broadcasting addition", "iter()/next() on DataLoader",
           "positional embeddings"),
    refs=("torch.arange", "DataLoader"),
    promo="src/from_scratch_lib/book1/data.py",
    test="tests/book1/test_data.py",
    fast=True,
    priority=11,
)
T(
    "m07_03_pretraining", "M7.3 Cross-Entropy, Perplexity, and Pretraining", "M7",
    "book1", (150, 172), f"{D7}/m07_03_pretraining.ipynb",
    [
        "7.8 Cross-entropy for language models",
        "7.9 Perplexity",
        "7.10 AdamW and the pretraining loop",
        "7.11 Evaluating a pretrained model",
    ],
    deps=("m07_02_dataset_embeddings", "m06_04_gpt_architecture", "m02_01_optimizers"),
    owned=("F.cross_entropy", "nn.CrossEntropyLoss", "perplexity", ".flatten(0, 1)"),
    refs=(".view", "torch.optim.AdamW"),
    promo="src/from_scratch_lib/book1/training.py",
    test="tests/book1/test_training.py",
    fast=True,
    priority=12,
)
T(
    "m07_04_decoding", "M7.4 Decoding Strategies", "M7", "book1",
    (173, 180), f"{D7}/m07_04_decoding.ipynb",
    [
        "7.12 Greedy decoding",
        "7.13 Temperature and top-k sampling",
        "7.14 Top-p sampling and repetition control",
    ],
    deps=("m07_03_pretraining",),
    owned=("torch.multinomial", "torch.topk", "torch.bincount", "torch.where"),
    refs=(".softmax", "torch.argmax"),
    promo="src/from_scratch_lib/book1/generate.py",
    test="tests/book1/test_generate.py",
    priority=13,
)
T(
    "m07_05_pretrained_weights", "M7.5 Checkpoints and Real GPT-2 Weights", "M7",
    "book1", (181, 190), f"{D7}/m07_05_pretrained_weights.ipynb",
    [
        "7.15 Checkpointing a full training state",
        "7.16 Loading GPT-2 weights",
        "7.17 Verifying a pretrained model",
    ],
    deps=("m07_04_decoding", "m01_03_regression_batches"),
    owned=("optimizer.state_dict()", "map_location", "huggingface_hub",
           "nn.Parameter(torch.tensor(...))"),
    refs=("state_dict", "safetensors.torch"),
    promo="src/from_scratch_lib/book1/gpt2.py",
    test="tests/book1/test_gpt2.py",
    fast=True,
    priority=14,
)
T(
    "m07_06_classification_finetuning", "M7.6 Fine-Tuning for Classification", "M7",
    "book1", (191, 225), f"{D7}/m07_06_classification_finetuning.ipynb",
    [
        "7.18 Fine-tuning for classification",
        "7.19 Replacing the language-model head",
        "7.20 Freezing the backbone and training the head",
        "7.21 Evaluating a spam classifier",
    ],
    deps=("m07_05_pretrained_weights",),
    owned=("selective layer freezing", "replacing model.out_head", "last-token slicing",
           "pandas"),
    refs=("nn.Linear", "F.cross_entropy", "requires_grad"),
    promo="src/from_scratch_lib/book1/classification.py",
    test="tests/book1/test_classification.py",
    fast=True,
    priority=15,
)
T(
    "m07_07_instruction_tuning", "M7.7 Instruction Tuning and Dynamic Batching", "M7",
    "book1", (226, 271), f"{D7}/m07_07_instruction_tuning.ipynb",
    [
        "7.22 Instruction tuning and data formatting",
        "7.23 Dynamic padding with a custom collate function",
        "7.24 Masking prompt tokens",
        "7.25 Instruction fine-tuning and response extraction",
    ],
    deps=("m07_06_classification_finetuning",),
    owned=("functools.partial", "custom collate_fn", "torch.nonzero",
           "F.cross_entropy(ignore_index=-100)", "dynamic padding"),
    refs=("DataLoader", "F.cross_entropy"),
    promo="src/from_scratch_lib/book1/instruction.py",
    test="tests/book1/test_instruction.py",
    fast=True,
    priority=16,
)
T(
    "m07_08_lora", "M7.8 Parameter-Efficient Fine-Tuning with LoRA", "M7",
    "book1", (344, 358), f"{D7}/m07_08_lora.ipynb",
    [
        "7.26 Low-rank adaptation (LoRA)",
        "7.27 Implementing LoRALinear",
        "7.28 Applying LoRA to attention and MLP layers",
        "7.29 Training and evaluating LoRA adapters",
    ],
    deps=("m07_06_classification_finetuning",),
    owned=("torch.nn.init.kaiming_uniform_", "model.named_children()", "isinstance",
           "setattr", "trainable-only parameter counting"),
    refs=("nn.Linear", "state_dict", "requires_grad"),
    promo="src/from_scratch_lib/book1/lora.py",
    test="tests/book1/test_lora.py",
    fast=True,
    priority=17,
)

# ===========================================================================
# M8 -- Generative models
# ===========================================================================
D8 = "08_generative"
T(
    "m08_01_gans", "M8.1 Generative Adversarial Networks", "M8", "dl",
    (406, 423), f"{D8}/m08_01_gans.ipynb",
    [
        "8.1 The adversarial game",
        "8.2 Generator and discriminator networks",
        "8.3 Training stability and mode collapse",
        "8.4 Conditional GANs",
    ],
    deps=("m03_02_cnn_classification",),
    owned=("nn.BCEWithLogitsLoss", "adversarial loss", "generator/discriminator"),
    refs=("nn.Conv2d", "nn.ConvTranspose2d"),
    priority=45,
)
T(
    "m08_02_diffusion", "M8.2 Diffusion Models", "M8", "dl",
    (456, 479), f"{D8}/m08_02_diffusion.ipynb",
    [
        "8.5 Forward diffusion: adding noise",
        "8.6 Reverse diffusion: learning to denoise",
        "8.7 The DDPM training objective",
        "8.8 Sampling images from noise",
    ],
    deps=("m08_01_gans", "m02_03_normalization_init"),
    owned=("diffusion noise schedule", "denoising loss", "timestep embedding"),
    refs=("nn.Conv2d", "F.mse_loss"),
    priority=46,
)
T(
    "m08_03_text_to_image", "M8.3 Conditioning Diffusion on Text", "M8", "dl",
    (480, 504), f"{D8}/m08_03_text_to_image.ipynb",
    [
        "8.9 Conditioning diffusion on text",
        "8.10 Classifier-free guidance",
        "8.11 Super-resolution and image-to-image diffusion",
    ],
    deps=("m08_02_diffusion",),
    owned=("classifier-free guidance", "text conditioning"),
    refs=("diffusion noise schedule", "nn.Embedding"),
    priority=47,
)
T(
    "m08_04_image_translation_gans", "M8.4 Image-to-Image Translation: Pix2Pix and CycleGAN", "M8", "dl",
    (424, 454), f"{D8}/m08_04_image_translation_gans.ipynb",
    [
        "8.12 Paired image-to-image translation and PatchGAN",
        "8.13 Feature-space perceptual loss",
        "8.14 Unpaired translation with CycleGAN",
        "8.15 Evaluating paired and unpaired translators",
    ],
    deps=("m08_01_gans", "m04_02_unet_segmentation"),
    owned=("PatchGAN", "cycle-consistency loss", "perceptual loss"),
    refs=("nn.BCEWithLogitsLoss", "skip connections", "nn.ConvTranspose2d"),
    fast=True,
    priority=48,
)

# ===========================================================================
# M9 -- Reinforcement learning and reasoning models
# ===========================================================================
D9 = "09_reasoning_rl"
T(
    "m09_01_rl_qlearning", "M9.1 Reinforcement Learning and Q-Learning", "M9", "dl",
    (588, 614), f"{D9}/m09_01_rl_qlearning.ipynb",
    [
        "9.1 Markov decision processes",
        "9.2 Q-learning and the Bellman update",
        "9.3 Epsilon-greedy exploration",
        "9.4 Playing Tetris with tabular Q-learning",
    ],
    deps=("m01_03_regression_batches",),
    owned=("Q-learning", "epsilon-greedy", "replay buffer"),
    refs=("torch.tensor", "torch.argmax"),
    priority=50,
)
T(
    "m09_02_dqn", "M9.2 Deep Q-Networks", "M9", "dl",
    (615, 630), f"{D9}/m09_02_dqn.ipynb",
    [
        "9.5 Deep Q-networks",
        "9.6 Replay buffers and target networks",
        "9.7 Training and evaluating a DQN agent",
    ],
    deps=("m09_01_rl_qlearning",),
    owned=("DQN", "target network"),
    refs=("replay buffer", "nn.Linear"),
    priority=51,
)
T(
    "m09_03_math_verifier", "M9.3 Building a Math Verifier", "M9", "book2",
    (82, 118), f"{D9}/m09_03_math_verifier.ipynb",
    [
        "9.8 Why reasoning needs verification",
        "9.9 Extracting boxed answers",
        "9.10 Symbolic equivalence with sympy",
        "9.11 Grading a math benchmark",
    ],
    deps=("m01_01_neuron_classification",),
    owned=("sympy", "boxed answer extraction", "mathematical equivalence"),
    refs=("torch.tensor",),
    promo="src/from_scratch_lib/book2/verifier.py",
    test="tests/book2/test_verifier.py",
    priority=52,
)
T(
    "m09_04_inference_scaling", "M9.4 Inference-Time Scaling", "M9", "book2",
    (119, 160), f"{D9}/m09_04_inference_scaling.ipynb",
    [
        "9.12 Chain-of-thought prompting",
        "9.13 Temperature and diversity",
        "9.14 Top-p sampling",
        "9.15 Self-consistency voting",
    ],
    deps=("m06_06_qwen3_model", "m09_03_math_verifier", "m07_04_decoding"),
    owned=("torch.sort", "torch.cumsum", "top-p nucleus sampling", "self-consistency"),
    refs=("torch.multinomial", "sympy"),
    promo="src/from_scratch_lib/book2/sampling.py",
    test="tests/book2/test_sampling.py",
    fast=True,
    priority=53,
)
T(
    "m09_05_logprob_refinement", "M9.5 Log Probabilities and Self-Refinement", "M9",
    "book2", (161, 203), f"{D9}/m09_05_logprob_refinement.ipynb",
    [
        "9.16 Token probabilities and log probabilities",
        "9.17 Scoring sequences and confidence",
        "9.18 Self-refinement loops",
        "9.19 When refinement helps",
        "9.20 Evaluating inference-time scaling",
    ],
    deps=("m06_06_qwen3_model", "m09_03_math_verifier"),
    owned=("F.log_softmax", "torch.gather", "sequence log-probability", "self-refinement"),
    refs=("sympy",),
    promo="src/from_scratch_lib/book2/scoring.py",
    test="tests/book2/test_scoring.py",
    fast=True,
    priority=54,
)
T(
    "m09_06_grpo", "M9.6 RLVR with GRPO", "M9", "book2",
    (204, 249), f"{D9}/m09_06_grpo.ipynb",
    [
        "9.21 RL for LLMs and verifiable rewards",
        "9.22 Group rollouts",
        "9.23 Rewards and advantages",
        "9.24 The GRPO loss",
        "9.25 The GRPO training loop",
    ],
    deps=("m09_04_inference_scaling", "m09_05_logprob_refinement"),
    owned=("GRPO", "group advantage", "clipped policy ratio", "torch.clamp", "torch.min"),
    refs=("F.log_softmax", ".detach", "sympy"),
    promo="src/from_scratch_lib/book2/grpo.py",
    test="tests/book2/test_grpo.py",
    fast=True,
    extra_refs=(("dl", 588, 630, "RL foundations and DQN"),),
    priority=55,
)
T(
    "m09_07_grpo_stabilization", "M9.7 Stabilizing GRPO", "M9", "book2",
    (250, 291), f"{D9}/m09_07_grpo_stabilization.ipynb",
    [
        "9.26 Tracking GRPO health",
        "9.27 Clipped policy ratios",
        "9.28 The KL penalty",
        "9.29 Format rewards and a stabilized trainer",
    ],
    deps=("m09_06_grpo",),
    owned=("KL divergence estimation", "entropy tracking"),
    refs=("torch.clamp", "clip_grad_norm_", ".detach"),
    promo="src/from_scratch_lib/book2/grpo_stable.py",
    test="tests/book2/test_grpo_stable.py",
    fast=True,
    priority=56,
)
T(
    "m09_08_distillation", "M9.8 Reasoning Distillation", "M9", "book2",
    (292, 329), f"{D9}/m09_08_distillation.ipynb",
    [
        "9.30 Distilling reasoning behavior",
        "9.31 Building a distillation dataset",
        "9.32 Soft-target loss",
        "9.33 Training and evaluating a distilled student",
    ],
    deps=("m09_05_logprob_refinement", "m09_03_math_verifier"),
    owned=("F.kl_div", "soft-target distillation"),
    refs=("F.log_softmax", "torch.optim.AdamW"),
    promo="src/from_scratch_lib/book2/distill.py",
    test="tests/book2/test_distill.py",
    fast=True,
    priority=57,
)
T(
    "m09_09_llm_evaluation", "M9.9 Evaluating LLMs: Benchmarks, Elo, and Judges", "M9", "book2",
    (402, 421), f"{D9}/m09_09_llm_evaluation.ipynb",
    [
        "9.34 Evaluation taxonomy for LLMs and reasoning models",
        "9.35 Multiple-choice evaluation (MMLU-style)",
        "9.36 Pairwise preferences and Elo leaderboards",
        "9.37 LLM-as-a-judge rubrics and position bias",
    ],
    deps=("m09_03_math_verifier", "m06_06_qwen3_model"),
    owned=("multiple-choice evaluation", "Elo rating", "LLM-as-a-judge"),
    refs=("sympy", "qwen3 model"),
    fast=True,
    extra_refs=(("book2", 26, 42, "reasoning model evaluation framing"),),
    priority=58,
)

# ===========================================================================
# M10 -- Efficient inference and deployment
# ===========================================================================
D10 = "10_deployment"
T(
    "m10_01_kv_cache_compile", "M10.1 KV Caching and torch.compile", "M10",
    "book2", (43, 81), f"{D10}/m10_01_kv_cache_compile.ipynb",
    [
        "10.1 The cost of sequential generation",
        "10.2 KV caching",
        "10.3 torch.compile",
        "10.4 Benchmarking inference speed",
    ],
    deps=("m06_06_qwen3_model",),
    owned=("torch.bfloat16", "MPS caveats", "KV cache preallocation",
           "in-place slice writes", "torch.compile", "tokenizers"),
    refs=("safetensors.torch",),
    promo="src/from_scratch_lib/book2/kv_cache.py",
    test="tests/book2/test_kv_cache.py",
    fast=True,
    priority=60,
)
T(
    "m10_02_batching_throughput", "M10.2 Batching and Throughput", "M10",
    "book2", (390, 401), f"{D10}/m10_02_batching_throughput.ipynb",
    [
        "10.5 Batching and padding",
        "10.6 Throughput versus latency",
        "10.7 Batched generation for evaluation and RL",
    ],
    deps=("m10_01_kv_cache_compile",),
    owned=("left/right padding masks", "position offsets", "batched generation"),
    refs=("KV cache preallocation", ".to(device)"),
    promo="src/from_scratch_lib/book2/batching.py",
    test="tests/book2/test_batching.py",
    fast=True,
    priority=61,
)
T(
    "m10_03_chat_capstone", "M10.3 Chat Interface and Capstone", "M10",
    "book2", (422, 433), f"{D10}/m10_03_chat_capstone.ipynb",
    [
        "10.8 From notebook to chat application",
        "10.9 A Chainlit single-turn interface",
        "10.10 Multi-turn chat and a capstone demo",
    ],
    deps=("m10_02_batching_throughput", "m09_04_inference_scaling"),
    owned=("chainlit", "chat history"),
    refs=("KV cache preallocation",),
    promo="src/from_scratch_lib/book2/chat.py",
    test="tests/book2/test_chat.py",
    fast=True,
    priority=62,
)
T(
    "m10_04_scaling_larger_llms", "M10.4 Scaling Up: Larger LLMs and Memory Budgets", "M10",
    "book2", (383, 389), f"{D10}/m10_04_scaling_larger_llms.ipynb",
    [
        "10.11 Larger dense Qwen3 configurations and the LLM pipeline",
        "10.12 Parameter and KV-cache VRAM budgeting",
        "10.13 Base versus reasoning checkpoints and practical deployment",
    ],
    deps=("m06_06_qwen3_model", "m10_01_kv_cache_compile"),
    owned=("VRAM budgeting", "quantized memory sizing"),
    refs=("KV cache preallocation", "torch.bfloat16"),
    fast=True,
    extra_refs=(("book1", 23, 38, "big-picture LLM pipeline and architecture overview"),),
    priority=63,
)

# ===========================================================================
# M11 -- Electives
# ===========================================================================
D11 = "11_electives"
T(
    "m11_01_graph_neural_networks", "M11.1 Graph Neural Networks", "M11", "dl",
    (506, 558), f"{D11}/m11_01_graph_neural_networks.ipynb",
    [
        "11.1 Graphs as data",
        "11.2 Graph convolutions",
        "11.3 Message passing",
        "11.4 Predicting molecular properties",
    ],
    deps=("m03_02_cnn_classification",),
    owned=("graph convolution", "message passing"),
    refs=("nn.Linear", "torch.zeros"),
    priority=70,
)
T(
    "m11_02_active_reservoir", "M11.2 Active Learning and Reservoir Computing", "M11", "dl",
    (560, 586), f"{D11}/m11_02_active_reservoir.ipynb",
    [
        "11.5 Active learning and uncertainty sampling",
        "11.6 Reservoir computing",
        "11.7 The Lorenz system",
        "11.8 Comparing classical and deep approaches",
    ],
    deps=("m01_03_regression_batches",),
    owned=("active learning", "reservoir computing"),
    refs=("nn.Linear", "torch.randn"),
    extra_refs=(("dl", 631, 651, "Lorenz system and reservoir computer implementation"),),
    priority=71,
)


# ===========================================================================
# Wave computation
# ===========================================================================
def compute_waves() -> None:
    by_id = {task["id"]: task for task in TASKS}
    waves = {task["id"]: 1 for task in TASKS}
    for _ in range(len(TASKS) + 5):
        changed = False
        for task in TASKS:
            value = 1
            for dep in task["depends_on"]:
                if dep not in by_id:
                    raise SystemExit(f"{task['id']}: dangling dependency {dep}")
                value = max(value, waves[dep] + 1)
            if value != waves[task["id"]]:
                waves[task["id"]] = value
                changed = True
        if not changed:
            break
    else:
        raise SystemExit("dependency cycle detected while computing waves")
    for task in TASKS:
        task["wave"] = waves[task["id"]]


def main() -> int:
    compute_waves()
    ids = [task["id"] for task in TASKS]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate task ids in build_seed")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_by": "scripts/build_seed.py",
        "course": "Deep Learning -> Modern LLM Architectures",
        "page_offsets": OFFSET,
        "task_count": len(TASKS),
        "tasks": TASKS,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(TASKS)} tasks)")
    modules = sorted({task["module"] for task in TASKS})
    for module in modules:
        subset = [task for task in TASKS if task["module"] == module]
        print(f"  {module}: {len(subset)} tasks")
    print(f"  promoted modules: {sum(1 for t in TASKS if t['promoted_module'])}")
    print(f"  owned gap APIs: {sum(len(t['owned_gap_apis']) for t in TASKS)}")
    max_wave = max(task["wave"] for task in TASKS)
    print(f"  waves: 1-{max_wave}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
