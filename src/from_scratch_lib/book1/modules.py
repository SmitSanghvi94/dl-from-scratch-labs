"""Normalization, activation, and residual blocks shared by the GPT lessons.

A transformer is a stack of identical blocks, and each block is two small
sub-networks wrapped in three cheap tricks that make deep stacks trainable:
normalization, a smooth activation, and residual shortcuts.  This module is the
long-term home of those tricks, matching the contracts in ``INTERFACES.md``.

Design notes
------------
* :class:`LayerNorm` normalizes the *last* dimension of whatever it is given, so
  the same object works on ``(B, C)`` rows and on ``(B, T, C)`` token grids
  without a reshape.  It owns one learnable scale and one learnable shift, both
  of width ``emb_dim``, and uses the *biased* variance (divide by ``n``) so that
  exported GPT-2 weights line up with this implementation.
* :class:`GELU` is the ``tanh`` approximation of the Gaussian error linear unit.
  It has no parameters, so it is a pure function of its input.
* :class:`FeedForward` is the position-wise half of a block: it widens the last
  dimension four times, applies :class:`GELU`, and narrows it back.  The input
  and output widths are equal, which is what lets blocks be stacked.
* :class:`TransformerBlock` is a *pre*-normalization block: each sub-layer is
  normalized on its way in, and its output is added to the unnormalized input
  through a shortcut.  ``forward`` preserves ``(B, T, C)`` exactly.

The block's token mixer is a compact single-head causal self-attention.  It is
deliberately private: the full multi-head attention has its own module and its
own lesson, and keeping this file free of that dependency means the normalization
and shortcut contracts can be tested before the attention chapter exists.
``cfg["n_heads"]`` is still validated here, because a block configuration that
could not support the multi-head mixer is a configuration error regardless.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

__all__ = ["FeedForward", "GELU", "LayerNorm", "TransformerBlock"]

#: Width multiplier inside :class:`FeedForward` (the book's ``emb_dim * 4``).
EXPANSION_FACTOR = 4

#: ``sqrt(2 / pi)``, the constant of the GELU ``tanh`` approximation.
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)

#: Every key a :class:`TransformerBlock` needs in its configuration mapping.
_REQUIRED_CFG_KEYS = ("emb_dim", "context_length", "n_heads", "drop_rate", "qkv_bias")


class LayerNorm(nn.Module):
    """Normalize each row of the last dimension, then rescale and shift it.

    For an input tensor ``x`` the module computes, along the last axis only::

        mean = x.mean(last axis)
        var  = x.var(last axis, unbiased=False)
        out  = scale * (x - mean) / sqrt(var + eps) + shift

    Args:
        emb_dim: Width of the last dimension, and therefore the length of both
            learnable vectors.
        eps: Positive constant added to the variance before the square root so
            a constant row (zero variance) cannot divide by zero.

    Shape:
        ``(..., emb_dim) -> (..., emb_dim)``.  The leading dimensions are
        untouched, so batches and token positions pass through unchanged.

    Raises:
        ValueError: if ``emb_dim`` is not positive or ``eps`` is not positive.
    """

    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        if emb_dim < 1:
            raise ValueError(f"emb_dim must be a positive integer, got {emb_dim}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.eps = float(eps)
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the normalized, rescaled, and shifted tensor."""
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

    def extra_repr(self) -> str:
        return f"emb_dim={self.scale.numel()}, eps={self.eps}"


class GELU(nn.Module):
    """The ``tanh`` approximation of the Gaussian error linear unit.

    ``GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))``.

    Unlike a rectifier it never has a flat zero region: for a negative input the
    output is small and negative, so the gradient there is small but non-zero.
    The module holds no parameters.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the activation elementwise, preserving shape, dtype, and device."""
        return 0.5 * x * (1 + torch.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    """The position-wise sub-network of a transformer block.

    It is ``emb_dim -> EXPANSION_FACTOR * emb_dim -> emb_dim`` with :class:`GELU`
    in between.  Every token position is transformed on its own, so the shape of
    the last dimension returns to where it started and blocks can be stacked.

    Args:
        cfg: A mapping that must contain ``emb_dim``.

    Raises:
        ValueError: if ``cfg`` has no ``emb_dim`` key or it is not positive.
    """

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        if "emb_dim" not in cfg:
            raise ValueError("cfg is missing the required key 'emb_dim'")
        emb_dim = int(cfg["emb_dim"])
        if emb_dim < 1:
            raise ValueError(f"cfg['emb_dim'] must be positive, got {cfg['emb_dim']}")
        hidden_dim = EXPANSION_FACTOR * emb_dim
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            GELU(),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(..., emb_dim)`` to ``(..., emb_dim)``, widening inside."""
        return self.layers(x)

    def extra_repr(self) -> str:
        return f"emb_dim={self.emb_dim}, hidden_dim={self.hidden_dim}"


class _SingleHeadAttention(nn.Module):
    """Compact causal self-attention used as a block's token mixer.

    One head, no dropout, no learned output gate: enough for a token to read the
    tokens before it, which is all the block needs in order to have something to
    put on the other side of a shortcut.  The multi-head version with its own
    ``d_out`` splits and dropout is a separate, later module.

    Args:
        emb_dim: Width of the token vectors (``C``).
        context_length: Longest sequence the mixer accepts.
        qkv_bias: Whether the four projections carry a bias term.
    """

    def __init__(self, emb_dim: int, context_length: int, qkv_bias: bool = False) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.context_length = context_length
        self.W_query = nn.Linear(emb_dim, emb_dim, bias=qkv_bias)
        self.W_key = nn.Linear(emb_dim, emb_dim, bias=qkv_bias)
        self.W_value = nn.Linear(emb_dim, emb_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(emb_dim, emb_dim, bias=qkv_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix ``(B, T, C)`` along ``T`` only, never looking at later positions."""
        _, num_tokens, width = x.shape
        if num_tokens > self.context_length:
            raise ValueError(
                f"sequence of {num_tokens} tokens exceeds context_length {self.context_length}"
            )
        mask = torch.triu(
            torch.ones(num_tokens, num_tokens, dtype=torch.bool, device=x.device), diagonal=1
        )
        query = self.W_query(x)
        key = self.W_key(x)
        value = self.W_value(x)
        attn = (query @ key.transpose(1, 2)) / math.sqrt(width)
        attn = attn.masked_fill(mask, float("-inf"))
        attn = attn.softmax(dim=-1)
        return self.out_proj(attn @ value)


class TransformerBlock(nn.Module):
    """A pre-normalization transformer block with two residual shortcuts.

    Each sub-layer follows the same three beats::

        shortcut = x
        x = sublayer(norm(x))
        x = x + shortcut

    so information can travel from the input of the block to its output without
    passing through a single weight matrix.  Dropout is applied to the sub-layer
    output *before* the addition, and ``scale``/``shift`` of both normalizers are
    learned parameters.

    Args:
        cfg: A mapping with ``emb_dim``, ``context_length``, ``n_heads``,
            ``drop_rate``, and ``qkv_bias``.

    Shape:
        ``(B, T, C) -> (B, T, C)`` with ``C == cfg["emb_dim"]`` and
        ``T <= cfg["context_length"]``.

    Raises:
        ValueError: if any required key is missing or any value is out of range.
    """

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        emb_dim, context_length, _n_heads, drop_rate, qkv_bias = _read_cfg(cfg)
        self.emb_dim = emb_dim
        self.context_length = context_length
        self.att = _SingleHeadAttention(emb_dim, context_length, qkv_bias)
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(emb_dim)
        self.norm2 = LayerNorm(emb_dim)
        self.drop_shortcut = nn.Dropout(drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run both pre-normalized sub-layers, adding each one's input back."""
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        return x + shortcut

    def extra_repr(self) -> str:
        return f"emb_dim={self.emb_dim}, context_length={self.context_length}"


def _read_cfg(cfg: Mapping[str, Any]) -> tuple[int, int, int, float, bool]:
    """Validate a block configuration and return it in canonical Python types.

    Raises:
        ValueError: naming the missing key, or the offending value and its range.
    """
    missing = [key for key in _REQUIRED_CFG_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"cfg is missing required keys: {missing}")
    emb_dim = int(cfg["emb_dim"])
    context_length = int(cfg["context_length"])
    n_heads = int(cfg["n_heads"])
    drop_rate = float(cfg["drop_rate"])
    qkv_bias = bool(cfg["qkv_bias"])
    if emb_dim < 1:
        raise ValueError(f"cfg['emb_dim'] must be positive, got {cfg['emb_dim']}")
    if context_length < 1:
        raise ValueError(f"cfg['context_length'] must be positive, got {cfg['context_length']}")
    if n_heads < 1:
        raise ValueError(f"cfg['n_heads'] must be positive, got {cfg['n_heads']}")
    if emb_dim % n_heads != 0:
        raise ValueError(
            f"cfg['emb_dim'] ({emb_dim}) must be divisible by cfg['n_heads'] ({n_heads})"
        )
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError(f"cfg['drop_rate'] must be in [0, 1), got {cfg['drop_rate']}")
    return emb_dim, context_length, n_heads, drop_rate, qkv_bias
