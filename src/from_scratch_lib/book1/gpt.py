"""The decoder-only GPT model, assembled from the parts the earlier lessons built.

A GPT is not a new kind of network: it is the pre-normalization transformer block
from ``modules.py`` stacked ``n_layers`` times, wrapped in two embedding tables
and two cheap linear layers.  What this module adds is exactly the scaffolding
that turns those parts into a language model:

* :class:`GPTModel` maps a batch of token ids ``(B, T)`` to one vector of
  next-token logits per position, ``(B, T, V)``.  Position information enters
  through a *learned* table, one row per slot in the context window, so the model
  cannot tell two tokens apart unless their positions differ.
* :func:`count_parameters` measures a model's size in scalar parameters.  It
  counts each tensor once, which matters here because weight tying deliberately
  makes two layers share one tensor.
* :func:`generate_text_simple` turns such a model into a text generator by
  repeating one step: crop the context to the window, read the logits of the last
  position, and append the most probable next token.

Design notes
------------
* **Weight tying.**  The token embedding table has shape ``(V, C)`` and the output
  head has shape ``(V, C)`` too, because a bias-free ``nn.Linear`` stores its
  weight transposed relative to the table.  That coincidence makes tying a single
  assignment.  It is off by default: separate tables give the model more freedom,
  and the lessons explicitly turn tying on with ``cfg["tie_embeddings"]``.
* **The context window is a hard limit.**  The position table has
  ``context_length`` rows, so a longer sequence has nowhere to go.  ``forward``
  refuses it with a ``ValueError`` before any tensor is indexed; the generation
  loop instead crops its input to the last ``context_size`` tokens, which is how
  an untrained model can keep writing past the window it was built for.
* **Greedy decoding only.**  :func:`generate_text_simple` picks the single most
  probable token at each step, so the same prompt always produces the same
  continuation.  Sampling with a temperature, top-k, or top-p filter is a later
  lesson; this one is deliberately about the mechanics of the loop.

The module matches the contract in ``INTERFACES.md`` and is verified against the
notebook's inline implementation on a seeded tensor.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from from_scratch_lib.book1.modules import LayerNorm, TransformerBlock

__all__ = ["GPTModel", "count_parameters", "generate_text_simple"]

#: Every key a :class:`GPTModel` needs in its configuration mapping.
_REQUIRED_CFG_KEYS = (
    "vocab_size",
    "context_length",
    "emb_dim",
    "n_heads",
    "n_layers",
    "drop_rate",
    "qkv_bias",
)


class GPTModel(nn.Module):
    """A decoder-only transformer language model.

    The forward pass is a fixed five-stage pipeline::

        in_idx (B, T) int64
          -> token embedding          (B, T, C)   a lookup per token id
          -> + position embedding     (B, T, C)   a lookup per slot 0..T-1
          -> embedding dropout        (B, T, C)   training only
          -> n_layers blocks          (B, T, C)   causal, so later slots are hidden
          -> final layer norm         (B, T, C)   one last rescale
          -> output head              (B, T, V)   one logit per vocabulary entry

    Every position gets its own next-token prediction, which is what makes a
    single forward pass enough to train on a whole sequence: position ``t``
    predicts token ``t + 1`` and is never allowed to see anything after ``t``.

    Args:
        cfg: A mapping with ``vocab_size``, ``context_length``, ``emb_dim``,
            ``n_heads``, ``n_layers``, ``drop_rate``, and ``qkv_bias``.  The
            optional key ``tie_embeddings`` (default ``False``) makes the output
            head share the token embedding's weight tensor.

    Shape:
        ``(B, T)`` integer token ids -> ``(B, T, V)`` float32 logits, on the
        same device as the input, for ``T <= context_length``.

    Raises:
        ValueError: if a required key is missing, a size is not positive,
            ``emb_dim`` is not divisible by ``n_heads``, or ``drop_rate`` is
            outside ``[0, 1)``.
    """

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        missing = [key for key in _REQUIRED_CFG_KEYS if key not in cfg]
        if missing:
            raise ValueError(f"cfg is missing required keys: {missing}")

        self.vocab_size = int(cfg["vocab_size"])
        self.context_length = int(cfg["context_length"])
        self.emb_dim = int(cfg["emb_dim"])
        self.n_heads = int(cfg["n_heads"])
        self.n_layers = int(cfg["n_layers"])
        self.drop_rate = float(cfg["drop_rate"])
        self.qkv_bias = bool(cfg["qkv_bias"])
        self.tie_embeddings = bool(cfg.get("tie_embeddings", False))

        for name, value in (
            ("vocab_size", self.vocab_size),
            ("context_length", self.context_length),
            ("emb_dim", self.emb_dim),
            ("n_heads", self.n_heads),
            ("n_layers", self.n_layers),
        ):
            if value < 1:
                raise ValueError(f"cfg[{name!r}] must be positive, got {cfg[name]!r}")
        if self.emb_dim % self.n_heads != 0:
            raise ValueError(
                f"cfg['emb_dim'] ({self.emb_dim}) must be divisible by "
                f"cfg['n_heads'] ({self.n_heads})"
            )
        if not 0.0 <= self.drop_rate < 1.0:
            raise ValueError(f"cfg['drop_rate'] must be in [0, 1), got {cfg['drop_rate']!r}")

        self.tok_emb = nn.Embedding(self.vocab_size, self.emb_dim)
        self.pos_emb = nn.Embedding(self.context_length, self.emb_dim)
        self.drop_emb = nn.Dropout(self.drop_rate)
        self.trf_blocks = nn.ModuleList(
            TransformerBlock(cfg) for _ in range(self.n_layers)
        )
        self.final_norm = LayerNorm(self.emb_dim)
        self.out_head = nn.Linear(self.emb_dim, self.vocab_size, bias=False)
        if self.tie_embeddings:
            # One tensor, two names: every gradient that reaches either layer
            # lands in the same buffer, and the optimizer updates it once.
            self.out_head.weight = self.tok_emb.weight

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        """Return next-token logits for every position of every row.

        Args:
            in_idx: ``(B, T)`` integer token ids.

        Returns:
            ``(B, T, V)`` float32 logits on the input's device.

        Raises:
            ValueError: if ``in_idx`` is not 2-D, does not hold integer ids, is
                longer than ``context_length``, or holds an id outside
                ``[0, vocab_size)``.
        """
        if in_idx.dim() != 2:
            raise ValueError(f"in_idx must have shape (B, T), got {tuple(in_idx.shape)}")
        if in_idx.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"in_idx must hold integer token ids, got dtype {in_idx.dtype}")
        seq_len = in_idx.shape[1]
        if seq_len > self.context_length:
            raise ValueError(
                f"sequence of {seq_len} tokens exceeds context_length {self.context_length}"
            )
        if seq_len == 0:
            raise ValueError("in_idx must contain at least one token per row")
        if bool(in_idx.lt(0).any()) or bool(in_idx.ge(self.vocab_size).any()):
            raise ValueError(f"token ids must lie in [0, {self.vocab_size})")

        positions = torch.arange(seq_len, device=in_idx.device)
        x = self.tok_emb(in_idx) + self.pos_emb(positions)
        x = self.drop_emb(x)
        for block in self.trf_blocks:
            x = block(x)
        return self.out_head(self.final_norm(x))

    def extra_repr(self) -> str:
        """Describe the model's size in ``print(model)`` output."""
        return (
            f"vocab_size={self.vocab_size}, context_length={self.context_length}, "
            f"emb_dim={self.emb_dim}, n_heads={self.n_heads}, n_layers={self.n_layers}, "
            f"drop_rate={self.drop_rate}, tie_embeddings={self.tie_embeddings}"
        )


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """Count the scalar parameters of *model*.

    ``nn.Module.parameters()`` removes duplicates, so a tensor shared by two
    layers — a tied output head, for example — is counted once.  That is the
    number a memory budget cares about: there is only one copy in storage.

    Args:
        model: Any ``nn.Module``.
        trainable_only: When ``True``, skip parameters with ``requires_grad``
            set to ``False`` (frozen layers, for example).

    Returns:
        The number of scalar elements as a Python ``int``.
    """
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


@torch.no_grad()
def generate_text_simple(
    model: GPTModel, idx: torch.Tensor, max_new_tokens: int, context_size: int
) -> torch.Tensor:
    """Extend *idx* by *max_new_tokens* greedy next-token predictions.

    One iteration is: crop the running sequence to its last ``context_size``
    tokens (the model's window), forward those ids, keep the logits of the final
    position, turn them into probabilities, and append the index of the largest
    one.  The appended token becomes part of the input on the next iteration, so
    the context grows by one each round until ``max_new_tokens`` steps are done.

    Args:
        model: A :class:`GPTModel` (or anything with the same forward contract).
        idx: ``(B, T)`` integer token ids that seed the generation.
        max_new_tokens: How many tokens to append.  ``0`` returns ``idx``.
        context_size: Window length to crop to; it must not exceed the model's
            ``context_length``.

    Returns:
        ``(B, T + max_new_tokens)`` integer token ids on the input's device.

    Raises:
        ValueError: if ``max_new_tokens`` is negative, ``context_size`` is not a
            positive integer, or ``idx`` is not a 2-D integer tensor.
    """
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    if context_size < 1:
        raise ValueError(f"context_size must be a positive integer, got {context_size}")
    if idx.dim() != 2 or idx.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"idx must be a 2-D integer tensor of shape (B, T), got "
            f"shape {tuple(idx.shape)} and dtype {idx.dtype}"
        )

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits = model(idx_cond)
        logits = logits[:, -1, :]
        probabilities = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probabilities, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
