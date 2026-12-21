"""The assembled Qwen3 language model (M6.6: Assembling and Running a Qwen3 Model).

The lesson notebook ``06_transformers/m06_06_qwen3_model.ipynb`` builds the same
scaffolding inline, one measured step at a time: a residual block around the
primitives from ``qwen3_layers`` (RMSNorm, grouped-query attention, SwiGLU), then
a stack of blocks between a token table and an output head.  This module is the
cleaned-up, typed version of that final code; the public surface (names,
arguments, shapes) is fixed by ``INTERFACES.md``.

Design notes
------------
* **Pre-normalization.**  Both sublayers read a normalized copy of the residual
  stream and write their result back through an addition.  The stream itself is
  never normalized, so its magnitude can grow from layer to layer while each
  sublayer still sees a controlled input.
* **No position table.**  Rotary embeddings rotate queries and keys by their
  position inside the attention layer, so the model owns no learned position
  parameters at all.
* **Optional weight tying.**  The token table and the output head are both
  ``(V, C)``, so ``cfg["tie_embeddings"]`` can make the head share the table's
  parameter.  The published Qwen3-0.6B checkpoint does exactly that, which is why
  its nameplate reads 0.6B rather than 0.75B.
* **Optional ``hidden_dim``.**  The SwiGLU width is not part of the required
  configuration; when the key is absent the block uses the LLaMA-style
  ``round(8 / 3 * emb_dim)`` default from :class:`SwiGLU`.  Supplying it makes the
  feed-forward match a published checkpoint exactly (3072 for Qwen3-0.6B).
* **KV-cache pass-through.**  ``forward`` accepts the same mutable
  ``{layer_idx: (keys, values)}`` mapping as the attention layer and hands it to
  every block with the right layer index, so cached decoding is a matter of one
  token at a time with ``start_pos`` set to the current prefix length.

The module is verified against the notebook's inline implementation on a seeded
tensor by the notebook's final library-check cell.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

import torch
from torch import nn

from from_scratch_lib.book2.qwen3_layers import GroupedQueryAttention, RMSNorm, SwiGLU

__all__ = ["Qwen3Block", "Qwen3Model", "count_parameters"]

#: Every key a :class:`Qwen3Block` or :class:`Qwen3Model` needs in its config.
_REQUIRED_CFG_KEYS = (
    "vocab_size",
    "context_length",
    "emb_dim",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "n_layers",
    "drop_rate",
    "rope_theta",
    "qk_norm",
    "tie_embeddings",
)

#: Keys that must hold a positive integer.
_POSITIVE_INT_KEYS = (
    "vocab_size",
    "context_length",
    "emb_dim",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "n_layers",
)


def _validate_cfg(cfg: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` naming the first offending configuration value."""
    missing = [key for key in _REQUIRED_CFG_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"cfg is missing required keys: {missing}")
    for key in _POSITIVE_INT_KEYS:
        if int(cfg[key]) < 1:
            raise ValueError(f"cfg[{key!r}] must be a positive integer, got {cfg[key]!r}")
    hidden_dim = cfg.get("hidden_dim")
    if hidden_dim is not None and int(hidden_dim) < 1:
        raise ValueError(f"cfg['hidden_dim'] must be a positive integer, got {hidden_dim!r}")
    if not 0.0 <= float(cfg["drop_rate"]) < 1.0:
        raise ValueError(f"cfg['drop_rate'] must be in [0, 1), got {cfg['drop_rate']!r}")


class Qwen3Block(nn.Module):
    """One pre-normalized transformer block with modern Qwen3 sublayers.

    The block is two residual additions around two sublayers::

        x  (B, T, C)
          -> norm1                RMSNorm
          -> attention            grouped-query attention with QK-Norm and RoPE
          -> + x                  residual stream, shape unchanged
          -> norm2                RMSNorm
          -> feed-forward         SwiGLU
          -> + x                  residual stream, shape unchanged

    Args:
        cfg: A mapping with the keys listed in ``INTERFACES.md``; the optional
            key ``hidden_dim`` fixes the SwiGLU width instead of using its
            default ratio.

    Shape:
        ``(B, T, emb_dim) -> (B, T, emb_dim)``, same dtype and device.

    Raises:
        ValueError: if a required key is missing or a size is invalid.
    """

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        _validate_cfg(cfg)
        emb_dim = int(cfg["emb_dim"])
        dropout = float(cfg["drop_rate"])
        hidden_dim = cfg.get("hidden_dim")

        self.norm1 = RMSNorm(emb_dim)
        self.att = GroupedQueryAttention(
            d_model=emb_dim,
            num_heads=int(cfg["n_heads"]),
            num_kv_heads=int(cfg["n_kv_heads"]),
            head_dim=int(cfg["head_dim"]),
            max_seq_len=int(cfg["context_length"]),
            rope_theta=float(cfg["rope_theta"]),
            qk_norm=bool(cfg["qk_norm"]),
            dropout=dropout,
        )
        self.norm2 = RMSNorm(emb_dim)
        self.ff = SwiGLU(
            emb_dim,
            hidden_dim=None if hidden_dim is None else int(hidden_dim),
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        start_pos: int = 0,
        kv_cache: MutableMapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        layer_idx: int = 0,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the residual stream after attention and feed-forward."""
        x = x + self.att(
            self.norm1(x),
            position_ids=position_ids,
            start_pos=start_pos,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            attention_mask=attention_mask,
        )
        return x + self.ff(self.norm2(x))

    def extra_repr(self) -> str:
        """Describe the two sublayers in ``print(model)`` output."""
        return f"emb_dim={self.att.d_model}, attention={type(self.att).__name__}"


class Qwen3Model(nn.Module):
    """A decoder-only Qwen3 language model.

    The forward pass is one measured pipeline::

        in_idx (B, T) int64
          -> token embedding        (B, T, C)    one learned vector per token id
          -> n_layers blocks        (B, T, C)    causal; later slots stay hidden
          -> final RMSNorm          (B, T, C)    one last rescale
          -> output head            (B, T, V)    one next-token logit per position

    Args:
        cfg: A mapping with ``vocab_size``, ``context_length``, ``emb_dim``,
            ``n_heads``, ``n_kv_heads``, ``head_dim``, ``n_layers``,
            ``drop_rate``, ``rope_theta``, ``qk_norm``, and ``tie_embeddings``.
            The optional key ``hidden_dim`` is passed to every block.

    Shape:
        ``(B, T)`` integer token ids -> ``(B, T, V)`` float32 logits on the
        input's device, for ``start_pos + T <= context_length``.

    Raises:
        ValueError: if the configuration is invalid, ``in_idx`` is not a 2-D
            integer tensor, an id lies outside ``[0, vocab_size)``, or the
            requested positions run past the context window.
    """

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        _validate_cfg(cfg)
        self.cfg = dict(cfg)
        self.vocab_size = int(cfg["vocab_size"])
        self.context_length = int(cfg["context_length"])
        self.emb_dim = int(cfg["emb_dim"])
        self.n_heads = int(cfg["n_heads"])
        self.n_layers = int(cfg["n_layers"])
        self.tie_embeddings = bool(cfg["tie_embeddings"])

        self.tok_emb = nn.Embedding(self.vocab_size, self.emb_dim)
        self.trf_blocks = nn.ModuleList(Qwen3Block(cfg) for _ in range(self.n_layers))
        self.final_norm = RMSNorm(self.emb_dim)
        self.out_head = nn.Linear(self.emb_dim, self.vocab_size, bias=False)
        if self.tie_embeddings:
            # One tensor, two names: gradients from both roles land in the same
            # buffer and the optimizer updates it once.
            self.out_head.weight = self.tok_emb.weight

    def forward(
        self,
        in_idx: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        start_pos: int = 0,
        kv_cache: MutableMapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return next-token logits ``(B, T, V)`` for ``in_idx``."""
        if in_idx.ndim != 2:
            raise ValueError(f"in_idx must have shape (B, T), got {tuple(in_idx.shape)}")
        if in_idx.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"in_idx must hold integer token ids, got dtype {in_idx.dtype}")
        seq_len = in_idx.shape[1]
        if seq_len < 1:
            raise ValueError("in_idx must contain at least one token per row")
        if start_pos < 0:
            raise ValueError(f"start_pos must be non-negative, got {start_pos}")
        if start_pos + seq_len > self.context_length:
            raise ValueError(
                f"positions {start_pos}..{start_pos + seq_len - 1} exceed "
                f"context_length {self.context_length}"
            )
        if bool(in_idx.lt(0).any()) or bool(in_idx.ge(self.vocab_size).any()):
            raise ValueError(f"token ids must lie in [0, {self.vocab_size})")
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape[0] != in_idx.shape[0]:
                raise ValueError(
                    f"attention_mask must have shape ({in_idx.shape[0]}, T_total), "
                    f"got {tuple(attention_mask.shape)}"
                )
            if attention_mask.dtype != torch.bool:
                raise ValueError(
                    f"attention_mask must have dtype torch.bool, got {attention_mask.dtype}"
                )
            if attention_mask.shape[1] < seq_len:
                raise ValueError(
                    f"attention_mask width {attention_mask.shape[1]} is smaller than "
                    f"sequence length {seq_len}"
                )
            if position_ids is None:
                full_pos = (
                    attention_mask.to(device=in_idx.device, dtype=torch.long).cumsum(dim=1) - 1
                ).clamp(min=0)
                position_ids = full_pos[:, -seq_len:]

        x = self.tok_emb(in_idx)
        for layer_idx, block in enumerate(self.trf_blocks):
            x = block(
                x,
                position_ids=position_ids,
                start_pos=start_pos,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                attention_mask=attention_mask,
            )
        return self.out_head(self.final_norm(x))

    def extra_repr(self) -> str:
        """Describe the model's size in ``print(model)`` output."""
        return (
            f"vocab_size={self.vocab_size}, context_length={self.context_length}, "
            f"emb_dim={self.emb_dim}, n_heads={self.n_heads}, n_layers={self.n_layers}, "
            f"tie_embeddings={self.tie_embeddings}"
        )


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """Count the scalar parameters of *model*.

    ``nn.Module.parameters()`` removes duplicates, so a tensor shared by two
    layers — a tied output head, for example — is counted once.  That is the
    number a memory budget cares about: there is one copy in storage.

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
