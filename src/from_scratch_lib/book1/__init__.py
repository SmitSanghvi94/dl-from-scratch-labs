"""Book 1 components, promoted chapter by chapter.

Lessons build each piece inline first; only verified implementations land here.
"""

from __future__ import annotations

from from_scratch_lib.book1.attention import MultiHeadAttention
from from_scratch_lib.book1.classification import (
    SpamDataset,
    replace_output_head,
)
from from_scratch_lib.book1.data import (
    GPTDatasetV1,
    create_dataloader_v1,
)
from from_scratch_lib.book1.generate import generate
from from_scratch_lib.book1.gpt import (
    GPTModel,
    count_parameters,
    generate_text_simple,
)
from from_scratch_lib.book1.gpt2 import (
    assign,
    download_and_load_gpt2,
    load_weights_into_gpt,
)
from from_scratch_lib.book1.instruction import (
    InstructionDataset,
    custom_collate_fn,
)
from from_scratch_lib.book1.lora import (
    LoRALinear,
    apply_lora,
    lora_parameters,
    mark_only_lora_trainable,
)
from from_scratch_lib.book1.modules import (
    GELU,
    FeedForward,
    LayerNorm,
    TransformerBlock,
)
from from_scratch_lib.book1.schedules import (
    WarmupCosineSchedule,
    train_with_schedule,
)
from from_scratch_lib.book1.tokenizer import (
    SPECIAL_TOKENS,
    SimpleTokenizerV2,
    build_vocab,
    get_gpt2_encoding,
    tokenize,
)
from from_scratch_lib.book1.training import (
    calc_loss_batch,
    calc_loss_loader,
    evaluate_model,
    train_model_simple,
)
from from_scratch_lib.book1.transformer import (
    PositionalEncoding,
    TransformerClassifier,
)

__all__: list[str] = [
    "FeedForward",
    "GELU",
    "GPTDatasetV1",
    "GPTModel",
    "InstructionDataset",
    "LayerNorm",
    "LoRALinear",
    "MultiHeadAttention",
    "PositionalEncoding",
    "SPECIAL_TOKENS",
    "SimpleTokenizerV2",
    "SpamDataset",
    "TransformerBlock",
    "TransformerClassifier",
    "WarmupCosineSchedule",
    "apply_lora",
    "assign",
    "build_vocab",
    "calc_loss_batch",
    "calc_loss_loader",
    "count_parameters",
    "create_dataloader_v1",
    "custom_collate_fn",
    "download_and_load_gpt2",
    "evaluate_model",
    "generate",
    "generate_text_simple",
    "get_gpt2_encoding",
    "load_weights_into_gpt",
    "lora_parameters",
    "mark_only_lora_trainable",
    "replace_output_head",
    "tokenize",
    "train_model_simple",
    "train_with_schedule",
]
