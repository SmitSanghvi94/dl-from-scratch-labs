"""Causal multi-head self-attention: the token mixer every GPT lesson reuses.

A transformer block does two things to a grid of token vectors: it lets the
tokens talk to each other (attention) and then lets each token think on its own
(feed-forward network).  This module is the first half, matching the contract in
``INTERFACES.md`` so that later chapters can import it instead of rebuilding it.

Why multi-head and why causal
-----------------------------
A single attention head computes one weighted average of the value vectors per
token, so it can express one notion of "which earlier tokens matter".  Language
needs several at once (a head can track the subject, another the tense, another
the enclosing clause), so the output width is split into ``num_heads`` blocks of
``head_dim`` and each block runs its own score-and-average pass.  Splitting one
wide projection instead of building separate narrow projections means the whole
mixer needs a single matmul per stream, which is cheaper and is what this class
does.

The mask makes the mixer *causal*: position ``t`` may only read positions
``<= t``.  Without it a language model would see the token it is asked to
predict, the training loss would collapse, and generation would be impossible.
:meth:`MultiHeadAttention.forward` therefore always applies the registered
causal mask, and accepts an optional extra mask for padding or other keys that
must be hidden.

Shapes
------
``x`` is ``(B, T, d_in)``, the projections map it to ``(B, T, d_out)``, the
width ``d_out`` is split into ``(B, T, H, D)`` with ``D = d_out // H``, and the
heads move in front of time to ``(B, H, T, D)`` so the batched matmul computes
one ``(T, T)`` score table per head.  The head outputs are moved back, flattened
to ``(B, T, d_out)``, and passed through the output projection.  The tensor that
comes out is the same shape as a single head's contribution, which is what lets
the caller stack mixer + residual add.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["MultiHeadAttention"]


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention over a ``(B, T, d_in)`` token grid.

    Args:
        d_in: Width of the incoming token vectors.
        d_out: Width of the returned context vectors.  Must be divisible by
            ``num_heads``.
        context_length: Longest sequence the module will ever see.  The causal
            mask buffer is built here once, then sliced down for shorter inputs.
        num_heads: Number of attention heads ``H``.  Each head works on
            ``head_dim = d_out // num_heads`` of the projected features.
        dropout: Probability of dropping an attention weight during training.
            ``0.0`` disables it, which is what the short lessons use.
        qkv_bias: Whether the query/key/value projections carry a bias term.

    Raises:
        ValueError: If any size is not a positive integer, if ``d_out`` is not
            divisible by ``num_heads``, or if ``dropout`` is outside ``[0, 1)``.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        num_heads: int,
        dropout: float = 0.0,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        for name, value in (
            ("d_in", d_in),
            ("d_out", d_out),
            ("context_length", context_length),
            ("num_heads", num_heads),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if d_out % num_heads != 0:
            raise ValueError(
                f"d_out must be divisible by num_heads, got d_out={d_out} and num_heads={num_heads}"
            )
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")

        self.d_in = d_in
        self.d_out = d_out
        self.context_length = context_length
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(float(dropout))

        # The mask lives in the state dict but is not a parameter: it is data
        # derived from ``context_length``, so it should follow the module to any
        # device without ever receiving a gradient.  ``True`` means "this future
        # position is forbidden".
        causal = torch.triu(
            torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("mask", causal)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Mix tokens along time.

        Args:
            x: Token grid of shape ``(B, T, d_in)``.
            mask: Optional extra boolean mask of shape ``(T, T)`` or broadcastable
                to ``(B, H, T, T)``.  ``True`` hides that key from that query.  It
                is applied *in addition* to the causal mask.

        Returns:
            Context vectors of shape ``(B, T, d_out)``, same dtype and device as
            ``x``.

        Raises:
            ValueError: If ``x`` is not 3-D, its last width is not ``d_in``, the
                sequence is longer than ``context_length``, or ``mask`` has the
                wrong trailing shape.
        """
        if x.dim() != 3:
            raise ValueError(f"x must have shape (B, T, d_in), got {tuple(x.shape)}")
        batch_size, num_tokens, width = x.shape
        if width != self.d_in:
            raise ValueError(f"x has width {width} but this module expects d_in={self.d_in}")
        if num_tokens > self.context_length:
            raise ValueError(
                f"sequence of {num_tokens} tokens exceeds context_length {self.context_length}"
            )

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # (B, T, H, D) -> (B, H, T, D): one (T, T) score table per head.
        keys = keys.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        values = values.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        causal = self.mask[:num_tokens, :num_tokens]
        attn_scores = attn_scores.masked_fill(causal, -torch.inf)
        if mask is not None:
            extra = mask if mask.dtype is torch.bool else mask.bool()
            if tuple(extra.shape[-2:]) != (num_tokens, num_tokens):
                raise ValueError(
                    "mask must end in (num_tokens, num_tokens) = "
                    f"({num_tokens}, {num_tokens}), got {tuple(extra.shape)}"
                )
            attn_scores = attn_scores.masked_fill(extra, -torch.inf)

        scale = self.head_dim**0.5
        attn_weights = torch.softmax(attn_scores / scale, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = attn_weights @ values
        context = context.transpose(1, 2)
        context = context.contiguous().view(batch_size, num_tokens, self.d_out)
        return self.out_proj(context)

    def extra_repr(self) -> str:
        """Describe the shape contract in ``print(module)`` output."""
        return (
            f"d_in={self.d_in}, d_out={self.d_out}, "
            f"context_length={self.context_length}, num_heads={self.num_heads}, "
            f"head_dim={self.head_dim}"
        )
