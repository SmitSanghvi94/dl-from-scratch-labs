"""Preallocated key/value cache for cached decoding (M10.1: KV Caching).

The lesson notebook ``10_deployment/m10_01_kv_cache_compile.ipynb`` builds this
cache inline, one measured step at a time, before using it to decode a tiny Qwen3
model.  This module is the cleaned-up, typed version of that final code; the
public surface (names, arguments, shapes) is fixed by ``INTERFACES.md``.

Design notes
------------
* **Preallocation, not concatenation.**  The usual first implementation of a KV
  cache grows two tensors with ``torch.cat`` at every decoding step.  That is
  simple and memory friendly, but it allocates a fresh buffer and copies the
  whole history on every token.  Here the buffers are allocated once, at
  construction, big enough for ``max_seq_len`` positions; a decoding step writes
  only the new slice and returns a view of the filled prefix.
* **In-place slice writes.**  ``keys[layer, :, :, start:start+T] = ...`` mutates
  the existing storage, so the addresses of already-cached positions never move
  and no history is copied.  The cost of a step is proportional to the number of
  *new* tokens, not to the length of the prefix.
* **One flat buffer for all layers.**  Keys live in
  ``(n_layers, B, H_kv, max_seq_len, D)``; indexing by ``layer_idx`` gives the
  attention layer its own slice of one allocation, which keeps the memory layout
  predictable and makes the total footprint one multiplication.
* **dtype is a knob, not an afterthought.**  LLM inference commonly stores
  activations in ``bfloat16``: the cache halves in size and the attention
  matmuls run in reduced precision.  ``update`` casts each incoming key/value
  tensor to the cache dtype, so callers can pass ``float32`` projections into a
  ``bfloat16`` cache and get back ``bfloat16`` slices.
* **The cache never guesses.**  A write that would run past ``max_seq_len``
  raises ``ValueError`` naming the offending numbers instead of silently
  truncating; a stale cache is a wrong answer, not a slow one.

The module is verified against the notebook's inline implementation on a seeded
tensor by the notebook's final library-check cell.
"""

from __future__ import annotations

import torch

__all__ = ["KVCache"]


class KVCache:
    """Fixed-size storage for the attention keys and values of every layer.

    During autoregressive decoding the keys and values of already-processed
    tokens never change, so they can be computed once and reused.  This object
    owns that storage: two tensors shaped
    ``(n_layers, batch_size, num_kv_heads, max_seq_len, head_dim)``, initially
    zero, plus a counter of how many positions have been written.

    Args:
        n_layers: Number of transformer blocks that will share the cache.
        batch_size: Number of sequences decoded in parallel (``B``).
        num_kv_heads: Number of key/value heads per layer (``H_kv``); with
            grouped-query attention this is smaller than the query head count.
        max_seq_len: Number of positions the cache can hold before it overflows.
        head_dim: Width of one key/value vector (``D``).
        dtype: Floating dtype of the buffers; ``torch.bfloat16`` halves the
            footprint at the cost of precision.
        device: Device the buffers are allocated on.

    Shape:
        :meth:`update` receives keys and values shaped
        ``(batch_size, num_kv_heads, T, head_dim)`` and returns the filled prefix
        ``(batch_size, num_kv_heads, start_pos + T, head_dim)`` as a view into
        the preallocated buffers.

    Raises:
        ValueError: if a size is not a positive integer, ``dtype`` is not a
            floating dtype, or a later write would overflow the cache.
    """

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        for name, value in (
            ("n_layers", n_layers),
            ("batch_size", batch_size),
            ("num_kv_heads", num_kv_heads),
            ("max_seq_len", max_seq_len),
            ("head_dim", head_dim),
        ):
            if int(value) < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not torch.empty(0, dtype=dtype).is_floating_point():
            raise ValueError(f"dtype must be a floating point dtype, got {dtype}")

        self.n_layers = int(n_layers)
        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.max_seq_len = int(max_seq_len)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)

        shape = (self.n_layers, self.batch_size, self.num_kv_heads, self.max_seq_len, self.head_dim)
        # One allocation per side, sized for the worst case: no per-step growth.
        self.keys = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.values = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self._seq_len = 0

    @property
    def seq_len(self) -> int:
        """Number of positions written so far (the length of the filled prefix)."""
        return self._seq_len

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write one layer's new keys/values and return the whole filled prefix.

        Args:
            layer_idx: Which transformer block is writing (``0 <= layer_idx <
                n_layers``).
            k: New keys, shaped ``(batch_size, num_kv_heads, T, head_dim)``.
            v: New values, same shape as ``k``.
            start_pos: First free position in the cache; the new entries land in
                slots ``[start_pos, start_pos + T)``.

        Returns:
            ``(keys, values)`` views of shape
            ``(batch_size, num_kv_heads, start_pos + T, head_dim)`` that share
            storage with the cache, so attention can read history without a copy.
            The stored entries are detached from any autograd graph: the cache is
            an inference structure, not a differentiable buffer.

        Raises:
            ValueError: if ``layer_idx`` is out of range, ``k``/``v`` do not have
                the expected 4-D shape or sizes, ``start_pos`` is negative, or
                the write would run past ``max_seq_len``.
        """
        if not 0 <= int(layer_idx) < self.n_layers:
            raise ValueError(
                f"layer_idx must be in [0, {self.n_layers}), got {layer_idx!r}"
            )
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError(
                f"k and v must be (batch, num_kv_heads, T, head_dim), got "
                f"{tuple(k.shape)} and {tuple(v.shape)}"
            )
        if k.shape != v.shape:
            raise ValueError(f"k and v must have the same shape, got {tuple(k.shape)} vs {tuple(v.shape)}")
        expected = (self.batch_size, self.num_kv_heads, self.head_dim)
        if (k.shape[0], k.shape[1], k.shape[3]) != expected:
            raise ValueError(
                f"k/v must be (batch_size={expected[0]}, num_kv_heads={expected[1]}, "
                f"T, head_dim={expected[2]}), got {tuple(k.shape)}"
            )
        start_pos = int(start_pos)
        if start_pos < 0:
            raise ValueError(f"start_pos must be non-negative, got {start_pos}")
        num_new = k.shape[2]
        end = start_pos + num_new
        if end > self.max_seq_len:
            raise ValueError(
                f"cache overflow: positions {start_pos}..{end - 1} do not fit in "
                f"max_seq_len {self.max_seq_len}"
            )

        # A single in-place slice write per side: no copy of the cached history.
        # ``detach`` keeps the buffers out of the autograd graph: writing a
        # requires-grad tensor into a plain buffer would otherwise attach a
        # ``grad_fn`` to the buffer and keep the whole decoding step alive.
        self.keys[layer_idx, :, :, start_pos:end] = k.detach().to(
            device=self.device, dtype=self.dtype
        )
        self.values[layer_idx, :, :, start_pos:end] = v.detach().to(
            device=self.device, dtype=self.dtype
        )
        self._seq_len = max(self._seq_len, end)
        return (
            self.keys[layer_idx, :, :, :end],
            self.values[layer_idx, :, :, :end],
        )

    def reset(self) -> None:
        """Forget every cached position so the buffers can be reused.

        The storage is zeroed in place rather than reallocated, so the address
        handed out by earlier :meth:`update` calls stays valid.
        """
        self.keys.zero_()
        self.values.zero_()
        self._seq_len = 0

    def __repr__(self) -> str:
        """Describe the allocation in one line."""
        return (
            f"KVCache(n_layers={self.n_layers}, batch_size={self.batch_size}, "
            f"num_kv_heads={self.num_kv_heads}, max_seq_len={self.max_seq_len}, "
            f"head_dim={self.head_dim}, dtype={self.dtype}, seq_len={self._seq_len}, "
            f"device={self.device})"
        )
