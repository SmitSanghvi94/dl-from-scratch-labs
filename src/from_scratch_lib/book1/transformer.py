"""Encoder-side transformer pieces: positions and a sequence classifier.

Chapter 3 ended with attention, a mixer that lets tokens exchange information.
That mixer alone is blind to order: it treats its input as a bag of vectors.
This module supplies the two remaining ingredients of a real encoder.

* :class:`PositionalEncoding` adds a fixed, parameter-free pattern of sines and
  cosines to every token vector so that position ``i`` and position ``j`` become
  distinguishable, and so that the pair ``(i, j)`` carries a signal about their
  distance.
* :class:`TransformerClassifier` stacks pre-normalization encoder blocks on top
  of that embedding, pools the surviving token vectors into one vector per
  sequence, and maps it to class logits.  It is the shape used for sentiment
  analysis and every other sequence-classification task.

Design notes
------------
* The positional table is a registered **buffer**, built once in ``__init__``.
  It is data derived from two integers, never learned, so it must travel with
  the module and appear in ``state_dict`` without receiving a gradient.
* Attention inside the classifier is **bidirectional**: a sentiment decision
  may read the whole review, so the causal mask that GPT needs would only throw
  information away.  Each block is PyTorch's ``nn.TransformerEncoderLayer`` with
  ``norm_first=True``, i.e. normalization on the way *into* each sub-layer, the
  same pre-LN arrangement used by the GPT block in ``modules.py``.
* Padding is part of the contract.  Token id ``PAD_TOKEN_ID`` marks a position
  that holds no word; it is excluded from attention through
  ``src_key_padding_mask`` and excluded from the mean-pool.  A row that is
  *entirely* padding has no representation to pool, so it raises ``ValueError``
  instead of quietly producing a vector built from nothing.
"""

from __future__ import annotations

import math

import torch
from torch import nn

__all__ = ["PAD_TOKEN_ID", "PositionalEncoding", "TransformerClassifier"]

#: Token id that marks a padded position in a batch of variable-length reviews.
PAD_TOKEN_ID = 0


class PositionalEncoding(nn.Module):
    """Add a fixed sine/cosine position pattern to a ``(B, T, C)`` token grid.

    For position :math:`i` and feature pair :math:`j` the table holds

    .. math::

        PE_{i, 2j} = \\sin\\!\\left(\\frac{i}{10000^{2j/C}}\\right), \\quad
        PE_{i, 2j+1} = \\cos\\!\\left(\\frac{i}{10000^{2j/C}}\\right)

    so the fastest-moving pair (``j = 0``) completes a full turn every
    :math:`2\\pi` positions while the slowest pair barely moves across the whole
    context.  Each position therefore has its own signature, and, because a
    shifted position turns each pair by a fixed angle, relative offsets stay
    easy for the following layers to read.

    Args:
        context_length: Number of positions the table covers.  It is the
            longest sequence :meth:`forward` will accept.
        emb_dim: Width ``C`` of the token vectors, and of every table row.

    Shape:
        ``(B, T, C) -> (B, T, C)`` for ``T <= context_length``.

    Raises:
        ValueError: if either size is not a positive integer, if the input is
            not 3-D, if its width is not ``emb_dim``, or if it is longer than
            ``context_length``.
    """

    def __init__(self, context_length: int, emb_dim: int) -> None:
        super().__init__()
        for name, value in (("context_length", context_length), ("emb_dim", emb_dim)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        self.context_length = context_length
        self.emb_dim = emb_dim

        positions = torch.arange(context_length).unsqueeze(1)
        # Geometric spacing from 1 down to 1/10000: pair j turns at rate
        # 10000 ** (-2j / C).  ``arange(0, C, 2)`` yields ceil(C/2) rates,
        # which is exactly the number of sine columns even for an odd width.
        frequencies = torch.exp(
            torch.arange(0, emb_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / emb_dim)
        )
        table = torch.zeros(context_length, emb_dim)
        table[:, 0::2] = torch.sin(positions * frequencies)
        table[:, 1::2] = torch.cos(positions * frequencies[: emb_dim // 2])
        # (1, T, C): the leading 1 broadcasts over the batch, so one table
        # serves every example without being copied.
        self.register_buffer("pe", table.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x`` with the first ``T`` rows of the table added.

        Raises:
            ValueError: if ``x`` is not 3-D, or its width/length disagree with
                this module's ``emb_dim``/``context_length``.
        """
        if x.dim() != 3:
            raise ValueError(f"x must have shape (B, T, C), got {tuple(x.shape)}")
        if x.shape[-1] != self.emb_dim:
            raise ValueError(f"x has width {x.shape[-1]} but the encoding width is {self.emb_dim}")
        if x.shape[1] > self.context_length:
            raise ValueError(
                f"sequence of {x.shape[1]} tokens exceeds context_length {self.context_length}"
            )
        return x + self.pe[:, : x.shape[1]]

    def extra_repr(self) -> str:
        """Describe the table contract in ``print(module)`` output."""
        return f"context_length={self.context_length}, emb_dim={self.emb_dim}"


class TransformerClassifier(nn.Module):
    """Encoder-only transformer that maps padded token ids to class logits.

    The pipeline is::

        in_idx (B, T) int64
          -> token embedding          (B, T, C)
          -> + positional encoding    (B, T, C)   <- order becomes visible
          -> dropout                  (B, T, C)
          -> n_layers encoder blocks  (B, T, C)   <- bidirectional attention
          -> final layer norm         (B, T, C)
          -> masked mean over tokens  (B, C)      <- one vector per sequence
          -> linear head              (B, num_classes)

    Args:
        vocab_size: Number of token ids the embedding table can hold.
        context_length: Longest sequence accepted, in tokens.
        emb_dim: Model width ``C``.
        n_heads: Attention heads per block; must divide ``emb_dim``.
        n_layers: How many encoder blocks to stack.
        num_classes: Width of the output logits.
        drop_rate: Dropout probability used in the embedding, the blocks, and
            the attention weights.  ``0.0`` disables dropout everywhere.

    Shape:
        ``(B, T)`` integer token ids -> ``(B, num_classes)`` float32 logits.

    Raises:
        ValueError: for any non-positive size, an ``emb_dim`` that is not
            divisible by ``n_heads``, or a ``drop_rate`` outside ``[0, 1)``.
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        emb_dim: int,
        n_heads: int,
        n_layers: int,
        num_classes: int,
        drop_rate: float = 0.1,
    ) -> None:
        super().__init__()
        for name, value in (
            ("vocab_size", vocab_size),
            ("context_length", context_length),
            ("emb_dim", emb_dim),
            ("n_heads", n_heads),
            ("n_layers", n_layers),
            ("num_classes", num_classes),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if emb_dim % n_heads != 0:
            raise ValueError(
                f"emb_dim must be divisible by n_heads, got emb_dim={emb_dim} and n_heads={n_heads}"
            )
        if not 0.0 <= float(drop_rate) < 1.0:
            raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate!r}")

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.emb_dim = emb_dim
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.num_classes = num_classes
        self.drop_rate = float(drop_rate)

        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_enc = PositionalEncoding(context_length, emb_dim)
        self.drop_emb = nn.Dropout(self.drop_rate)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=emb_dim,
                nhead=n_heads,
                dim_feedforward=4 * emb_dim,
                dropout=self.drop_rate,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(emb_dim)
        self.out_head = nn.Linear(emb_dim, num_classes)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        """Classify every row of ``in_idx``.

        Args:
            in_idx: ``(B, T)`` integer token ids.  ``PAD_TOKEN_ID`` marks the
                positions that hold no word.

        Returns:
            ``(B, num_classes)`` float32 logits on the same device as ``in_idx``.

        Raises:
            ValueError: if ``in_idx`` is not 2-D, is not an integer tensor, has
                more tokens than ``context_length``, holds an id outside the
                vocabulary, or contains a row made only of padding.
        """
        if in_idx.dim() != 2:
            raise ValueError(f"in_idx must have shape (B, T), got {tuple(in_idx.shape)}")
        if in_idx.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"in_idx must hold integer token ids, got dtype {in_idx.dtype}")
        if in_idx.shape[1] > self.context_length:
            raise ValueError(
                f"sequence of {in_idx.shape[1]} tokens exceeds context_length {self.context_length}"
            )
        if bool(in_idx.lt(0).any()) or bool(in_idx.ge(self.vocab_size).any()):
            raise ValueError(f"token ids must lie in [0, {self.vocab_size})")

        valid = in_idx.ne(PAD_TOKEN_ID)
        if not bool(valid.any(dim=1).all()):
            raise ValueError("every row needs at least one non-pad token to pool over")

        # ``True`` in a key-padding mask means "ignore this key".
        padding = ~valid
        x = self.drop_emb(self.pos_enc(self.tok_emb(in_idx)))
        for block in self.blocks:
            x = block(x, src_key_padding_mask=padding)
        x = self.final_norm(x)

        keep = valid.unsqueeze(-1).to(x.dtype)
        pooled = (x * keep).sum(dim=1) / keep.sum(dim=1)
        return self.out_head(pooled)

    def extra_repr(self) -> str:
        """Describe the classifier contract in ``print(module)`` output."""
        return (
            f"vocab_size={self.vocab_size}, context_length={self.context_length}, "
            f"emb_dim={self.emb_dim}, n_heads={self.n_heads}, n_layers={self.n_layers}, "
            f"num_classes={self.num_classes}, drop_rate={self.drop_rate}"
        )
