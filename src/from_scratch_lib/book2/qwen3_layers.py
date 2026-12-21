"""Qwen3 architecture primitives (M6.5: Modern LLM Blocks).

The lesson notebook ``06_transformers/m06_05_qwen3_primitives.ipynb`` builds each
of these components inline on tiny tensors before using it in a real block.  This
module is the cleaned-up, typed version of exactly the same logic; the public
surface (names, arguments, shapes) is fixed by ``INTERFACES.md``.

Design notes
------------
* :class:`RMSNorm` divides each row of the last axis by its root mean square.  It
  keeps one learned scale and no shift, and does the arithmetic in ``float32`` so
  a ``bfloat16`` input is not quantized twice inside the normalization.
* :class:`RotaryPositionalEmbedding` precomputes the split-halves cosine/sine
  tables once per model.  ``forward`` expects ``(B, H, T, D)`` and rotates pairs
  of dimensions apart; the transform preserves each vector's length.
* :class:`SwiGLU` is the gated feed-forward block: ``down(silu(gate(x)) * up(x))``.
* :class:`GroupedQueryAttention` projects queries per query head but keys and
  values per key-value head, expands the latter with ``torch.repeat_interleave``,
  optionally QK-Norms both per head, and applies a causal mask.  An optional
  ``kv_cache`` mapping is read and updated in place as
  ``{layer_idx: (keys, values)}``.
"""

from __future__ import annotations

import math
from collections.abc import MutableMapping

import torch
from torch import nn

__all__ = ["GroupedQueryAttention", "RMSNorm", "RotaryPositionalEmbedding", "SwiGLU"]


class RMSNorm(nn.Module):
    """Root mean square normalization over the last axis.

    For an input row ``x`` of width ``d`` the module computes::

        out = scale * x / sqrt(mean(x ** 2) + eps)

    Unlike layer normalization it does **not** subtract the mean, so the output
    is not forced to zero mean or unit variance; it is only rescaled to a
    controlled magnitude.  There is no shift term, which is why the module owns
    one parameter vector instead of two.

    Args:
        dim: Width of the last axis, and therefore the length of ``scale``.
        eps: Positive constant under the square root so an all-zero row cannot
            divide by zero.

    Shape:
        ``(..., dim) -> (..., dim)``.  The computation runs in ``float32`` and
        the result is cast back to the input dtype.

    Raises:
        ValueError: if ``dim`` is not positive or ``eps`` is not positive.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be a positive integer, got {dim}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.eps = float(eps)
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the last axis with the root mean square, then scale it."""
        input_dtype = x.dtype
        x_float = x.to(torch.float32)
        variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        normalized = x_float * torch.rsqrt(variance + self.eps)
        return (normalized * self.scale.to(torch.float32)).to(input_dtype)

    def extra_repr(self) -> str:
        return f"dim={self.scale.numel()}, eps={self.eps}"


class RotaryPositionalEmbedding(nn.Module):
    """Rotate query/key vectors pair by pair according to their position.

    The module stores two non-persistent buffers of shape
    ``(max_seq_len, head_dim)``.  Row ``t`` holds the cosine (or sine) of
    ``t * inv_freq`` repeated twice, so the first half of a head vector is
    rotated against the second half ("split halves" layout).  Attention scores
    then depend on the *relative* offset of two positions, because rotating both
    vectors by their own angle leaves only the difference between the angles.

    Args:
        head_dim: Width of one attention head; must be even so it can be split.
        max_seq_len: Number of position rows to precompute.
        theta: Base of the frequency ladder (Qwen3 uses ``1_000_000.0``).

    Shape:
        ``(B, H, T, D) -> (B, H, T, D)`` with ``D == head_dim``.

    Raises:
        ValueError: if ``head_dim`` is not a positive even number, ``max_seq_len``
            is negative, or ``theta`` is not positive.
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 1_000_000.0) -> None:
        super().__init__()
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even number, got {head_dim}")
        if max_seq_len < 0:
            raise ValueError(f"max_seq_len must be non-negative, got {max_seq_len}")
        if theta <= 0:
            raise ValueError(f"theta must be positive, got {theta}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = float(theta)

        freq_indices = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (freq_indices / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = positions[:, None] * inv_freq[None, :]
        doubled_angles = torch.cat([angles, angles], dim=-1)
        self.register_buffer("cos_cached", torch.cos(doubled_angles), persistent=False)
        self.register_buffer("sin_cached", torch.sin(doubled_angles), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """Rotate ``(B, H, T, D)`` in place-free fashion and return the same shape."""
        if x.ndim != 4:
            raise ValueError(f"expected a (B, H, T, D) tensor, got shape {tuple(x.shape)}")
        batch, _heads, seq_len, head_dim = x.shape
        if head_dim != self.head_dim:
            raise ValueError(f"expected head_dim {self.head_dim}, got {head_dim}")
        if start_pos < 0:
            raise ValueError(f"start_pos must be non-negative, got {start_pos}")
        if seq_len == 0:
            return x

        if position_ids is None:
            positions = torch.arange(start_pos, start_pos + seq_len, device=x.device)
            if int(positions[-1]) >= self.max_seq_len:
                raise ValueError(
                    f"position {int(positions[-1])} needs at least {int(positions[-1]) + 1} "
                    f"table rows, but max_seq_len is {self.max_seq_len}"
                )
            cos = self.cos_cached[positions].unsqueeze(0).unsqueeze(0)
            sin = self.sin_cached[positions].unsqueeze(0).unsqueeze(0)
        else:
            positions = position_ids.to(device=x.device, dtype=torch.long)
            if positions.ndim == 1:
                positions = positions.unsqueeze(0).expand(batch, -1)
            if positions.ndim != 2 or positions.shape[0] != batch or positions.shape[1] != seq_len:
                raise ValueError(
                    f"position_ids must be (T,) or (B, T) = ({seq_len},) or ({batch}, {seq_len}), "
                    f"got shape {tuple(position_ids.shape)}"
                )
            if int(positions.max()) >= self.max_seq_len:
                raise ValueError(
                    f"position {int(positions.max())} needs at least "
                    f"{int(positions.max()) + 1} table rows, but max_seq_len is {self.max_seq_len}"
                )
            cos = self.cos_cached[positions].unsqueeze(1)
            sin = self.sin_cached[positions].unsqueeze(1)

        half = head_dim // 2
        first_half = x[..., :half]
        second_half = x[..., half:]
        rotated = torch.cat((-second_half, first_half), dim=-1)
        return (x * cos + rotated * sin).to(dtype=x.dtype)

    def extra_repr(self) -> str:
        return f"head_dim={self.head_dim}, max_seq_len={self.max_seq_len}, theta={self.theta}"


class SwiGLU(nn.Module):
    """The gated linear feed-forward block used by Qwen3.

    Two parallel projections widen the token vector, the first one is passed
    through SiLU and multiplied elementwise with the second one, and a third
    projection narrows the result back to the model width::

        hidden = silu(w_gate(x)) * w_up(x)
        out    = w_down(dropout(hidden))

    The multiplication is the gate: a channel whose gate value is near zero is
    suppressed, so the network can route information conditionally instead of
    applying one fixed nonlinearity to every channel.

    Args:
        dim: Input and output width of the block.
        hidden_dim: Width of the two parallel projections.  ``None`` selects the
            LLaMA-style ``round(8 / 3 * dim)``, which keeps the parameter count
            close to a standard ``4 * dim`` feed-forward block.
        dropout: Dropout probability applied to the widened activations.

    Shape:
        ``(..., dim) -> (..., dim)``; the last axis widens to ``hidden_dim``
        inside and returns to ``dim``.

    Raises:
        ValueError: if ``dim`` is not positive, ``hidden_dim`` is given but not
            positive, or ``dropout`` is outside ``[0, 1)``.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be a positive integer, got {dim}")
        if hidden_dim is None:
            hidden_dim = int(round(8 * dim / 3))
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be a positive integer, got {hidden_dim}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the gated widening and narrowing, preserving the last axis."""
        gated = torch.nn.functional.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.dropout(gated))

    def extra_repr(self) -> str:
        return f"dim={self.dim}, hidden_dim={self.hidden_dim}"


class GroupedQueryAttention(nn.Module):
    """Causal attention where several query heads share one key/value head.

    The query projection is full width (``num_heads * head_dim``), while the key
    and value projections are only ``num_kv_heads * head_dim`` wide.  After the
    projections, keys and values are broadcast to the query head count with
    ``torch.repeat_interleave(group_size, dim=1)``, so head ``h`` reads key/value
    head ``h // group_size``.  Fewer key/value heads mean fewer numbers to store
    and reload from the KV cache, at a small cost in expressivity.

    When ``qk_norm`` is true, a separate :class:`RMSNorm` is applied to each head
    vector of queries and keys before the rotation and the score computation, so
    the score scale cannot drift as training moves the projection weights.

    Args:
        d_model: Width of the token vectors entering and leaving the module.
        num_heads: Number of query heads.
        num_kv_heads: Number of key/value heads; must divide ``num_heads``.
        head_dim: Width of one head; must be even for the rotary rotation.
        max_seq_len: Number of position rows in the rotary table.
        rope_theta: Base of the rotary frequency ladder.
        qk_norm: Whether to apply the per-head query/key RMSNorm.
        dropout: Dropout probability on the attention weights.

    Shape:
        ``(B, T, d_model) -> (B, T, d_model)``.

    Raises:
        ValueError: naming the offending value when a head count does not divide,
            a width is not positive, the head width is not even, or dropout is
            outside ``[0, 1)``.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        rope_theta: float = 1_000_000.0,
        qk_norm: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be a positive integer, got {d_model}")
        if num_heads < 1:
            raise ValueError(f"num_heads must be a positive integer, got {num_heads}")
        if num_kv_heads < 1:
            raise ValueError(f"num_kv_heads must be a positive integer, got {num_kv_heads}")
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even number, got {head_dim}")
        if max_seq_len < 0:
            raise ValueError(f"max_seq_len must be non-negative, got {max_seq_len}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.group_size = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.d_out = num_heads * head_dim
        self.max_seq_len = max_seq_len
        self.dropout = nn.Dropout(dropout)

        self.q_proj = nn.Linear(d_model, self.d_out, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(self.d_out, d_model, bias=False)
        self.rope = RotaryPositionalEmbedding(head_dim, max_seq_len, theta=rope_theta)
        self.q_norm = RMSNorm(head_dim) if qk_norm else None
        self.k_norm = RMSNorm(head_dim) if qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        start_pos: int = 0,
        kv_cache: MutableMapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        layer_idx: int = 0,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``(B, T, d_model)`` attention output for the given tokens."""
        if x.ndim != 3:
            raise ValueError(f"expected a (B, T, d_model) tensor, got shape {tuple(x.shape)}")
        batch, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence of {seq_len} tokens exceeds max_seq_len {self.max_seq_len}"
            )

        queries = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        queries = queries.transpose(1, 2)
        keys_new = self.k_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)
        keys_new = keys_new.transpose(1, 2)
        values_new = self.v_proj(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)
        values_new = values_new.transpose(1, 2)

        if self.q_norm is not None:
            queries = self.q_norm(queries)
            keys_new = self.k_norm(keys_new)

        queries = self.rope(queries, position_ids=position_ids, start_pos=start_pos)
        keys_new = self.rope(keys_new, position_ids=position_ids, start_pos=start_pos)

        if kv_cache is None:
            keys, values = keys_new, values_new
        else:
            past = kv_cache.get(layer_idx)
            if past is None:
                keys, values = keys_new, values_new
            else:
                past_keys, past_values = past
                keys = torch.cat([past_keys, keys_new], dim=2)
                values = torch.cat([past_values, values_new], dim=2)
            kv_cache[layer_idx] = (keys, values)

        total_len = keys.shape[2]
        mask = torch.triu(
            torch.ones(total_len, total_len, dtype=torch.bool, device=x.device),
            diagonal=1,
        )[-seq_len:]
        keys = keys.repeat_interleave(self.group_size, dim=1)
        values = values.repeat_interleave(self.group_size, dim=1)

        scores = (queries @ keys.transpose(2, 3)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(mask, float("-inf"))
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape != (batch, total_len):
                raise ValueError(
                    f"attention_mask must have shape ({batch}, {total_len}), "
                    f"got {tuple(attention_mask.shape)}"
                )
            if attention_mask.dtype != torch.bool:
                raise ValueError(
                    f"attention_mask must have dtype torch.bool, got {attention_mask.dtype}"
                )
            mask_dev = attention_mask.to(device=x.device)
            key_pad = ~mask_dev[:, None, None, :]
            query_real = mask_dev[:, -seq_len:][:, None, :, None]
            scores = scores.masked_fill(key_pad, float("-inf"))
            # Avoid all -inf rows on padded queries so softmax and gradients stay finite.
            scores = torch.where(query_real, scores, torch.zeros_like(scores))
            weights = torch.softmax(scores, dim=-1) * query_real
            weights = self.dropout(weights)
        else:
            weights = self.dropout(torch.softmax(scores, dim=-1))
        context = (weights @ values).transpose(1, 2)
        context = context.contiguous().view(batch, seq_len, self.d_out)
        return self.o_proj(context)

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, num_heads={self.num_heads}, "
            f"num_kv_heads={self.num_kv_heads}, head_dim={self.head_dim}"
        )
