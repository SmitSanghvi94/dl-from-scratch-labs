"""Book 2 components, promoted chapter by chapter.

Lessons build each piece inline first; only verified implementations land here.
"""

from __future__ import annotations

from from_scratch_lib.book2.batching import (
    batched_generate,
    left_pad_batch,
)
from from_scratch_lib.book2.chat import (
    ChatSession,
    format_chat_prompt,
)
from from_scratch_lib.book2.distill import (
    distill_step,
    distillation_loss,
    teacher_completions,
)
from from_scratch_lib.book2.grpo import (
    clipped_policy_loss,
    group_advantages,
    grpo_loss,
)
from from_scratch_lib.book2.grpo_stable import GRPOTrainer
from from_scratch_lib.book2.kv_cache import KVCache
from from_scratch_lib.book2.qwen3_layers import (
    GroupedQueryAttention,
    RMSNorm,
    RotaryPositionalEmbedding,
    SwiGLU,
)
from from_scratch_lib.book2.qwen3_model import (
    Qwen3Block,
    Qwen3Model,
    count_parameters,
)
from from_scratch_lib.book2.sampling import (
    apply_temperature,
    sample_next_token,
    top_k_filter,
    top_p_filter,
)
from from_scratch_lib.book2.scoring import (
    score_completion,
    sequence_entropy,
    sequence_logprob,
    token_logprobs,
)
from from_scratch_lib.book2.verifier import (
    MathVerifier,
    extract_boxed,
    normalize_answer,
)

__all__: list[str] = [
    "ChatSession",
    "GRPOTrainer",
    "GroupedQueryAttention",
    "KVCache",
    "MathVerifier",
    "Qwen3Block",
    "Qwen3Model",
    "RMSNorm",
    "RotaryPositionalEmbedding",
    "SwiGLU",
    "apply_temperature",
    "batched_generate",
    "clipped_policy_loss",
    "count_parameters",
    "distill_step",
    "distillation_loss",
    "extract_boxed",
    "format_chat_prompt",
    "group_advantages",
    "grpo_loss",
    "left_pad_batch",
    "normalize_answer",
    "sample_next_token",
    "score_completion",
    "sequence_entropy",
    "sequence_logprob",
    "teacher_completions",
    "token_logprobs",
    "top_k_filter",
    "top_p_filter",
]
