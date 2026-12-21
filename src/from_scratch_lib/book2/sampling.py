"""Sampling controls for inference-time scaling (M9.4: Inference-Time Scaling).

The course notebook builds each step inline first; this module is the cleaned-up,
typed version of exactly the same logic:

* ``apply_temperature`` rescales logits, which makes a sampler explore more
  (temperature above 1) or commit harder (temperature below 1).
* ``top_k_filter`` keeps the ``k`` highest-probability tokens.
* ``top_p_filter`` keeps the smallest set of tokens whose cumulative mass reaches
  ``p`` -- the nucleus, so this is nucleus (top-p) sampling.
* ``sample_next_token`` ties the pieces together and draws one token per row.

``INTERFACES.md`` fixes the public surface.  The two filters receive *probability*
tensors (the parameter keeps the name ``logits`` from that contract), never mutate
their input, and raise ``ValueError`` for an invalid ``k`` or ``p``.  Rows are
renormalized so that a filtered distribution still sums to one.
"""

from __future__ import annotations

import torch

__all__ = ["apply_temperature", "sample_next_token", "top_k_filter", "top_p_filter"]


def _check_probabilities(probs: torch.Tensor) -> torch.Tensor:
    """Validate a ``(B, V)`` non-negative, finite, floating-point tensor."""
    if not isinstance(probs, torch.Tensor):
        raise ValueError(f"expected a torch.Tensor, got {type(probs).__name__}")
    if probs.ndim != 2:
        raise ValueError(f"expected a (B, V) tensor, got shape {tuple(probs.shape)}")
    if not probs.is_floating_point():
        raise ValueError(f"expected a floating-point tensor, got dtype {probs.dtype}")
    if not bool(torch.isfinite(probs).all()):
        raise ValueError("probabilities must be finite")
    if bool((probs < 0).any()):
        raise ValueError("probabilities must be non-negative")
    return probs


def _check_number(value: object, name: str) -> float:
    """Return *value* as a float, rejecting booleans and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    return float(value)


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide ``logits`` by a positive ``temperature``.

    ``temperature == 1`` leaves the scores alone, values below 1 sharpen the
    resulting distribution, and values above 1 flatten it.  The input tensor is
    returned unchanged as a new tensor; it is never modified in place.

    Raises:
        ValueError: if ``temperature`` is not a positive real number.
    """
    if not isinstance(logits, torch.Tensor):
        raise ValueError(f"expected a torch.Tensor, got {type(logits).__name__}")
    scaling = _check_number(temperature, "temperature")
    if scaling <= 0:
        raise ValueError(f"temperature must be positive, got {temperature!r}")
    return logits / scaling


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the ``k`` most probable tokens per row, renormalizing the rest.

    Args:
        logits: ``(B, V)`` tensor of probability scores (one row per batch item).
        k: number of tokens to keep, from 1 up to the row width ``V``.

    Returns:
        A new ``(B, V)`` tensor whose rows sum to one, with every dropped token
        set to zero.  ``logits`` itself is untouched.

    Raises:
        ValueError: if ``k`` is not an integer in ``[1, V]``, or if ``logits`` is
            not a valid ``(B, V)`` probability tensor.
    """
    probs = _check_probabilities(logits)
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"k must be an integer, got {k!r}")
    vocab_size = probs.shape[-1]
    if not 1 <= k <= vocab_size:
        raise ValueError(f"k must be in [1, {vocab_size}], got {k}")
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    kept = torch.zeros_like(probs).scatter(-1, sorted_idx[..., :k], sorted_probs[..., :k])
    total = kept.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return kept / total


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the smallest set of tokens whose cumulative probability reaches ``p``.

    This is nucleus (top-p) sampling: sort each row from largest to smallest,
    accumulate the mass, and keep a token while the mass *before* it is still
    below ``p``.  That rule includes the token that first crosses the threshold,
    which is why the kept mass is at least ``p``.  The highest-probability token
    is always kept as a fallback, so ``p`` close to zero still yields one token.

    Args:
        logits: ``(B, V)`` tensor of probability scores (one row per batch item).
        p: cumulative-mass threshold in ``(0, 1]``.

    Returns:
        A new ``(B, V)`` tensor whose rows sum to one, with the tail set to zero.
        ``logits`` itself is untouched.

    Raises:
        ValueError: if ``p`` is outside ``(0, 1]``, or if ``logits`` is not a
            valid ``(B, V)`` probability tensor.
    """
    probs = _check_probabilities(logits)
    threshold = _check_number(p, "top_p")
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {p!r}")
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    prefix = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
    keep = prefix < threshold
    keep[..., 0] = True
    kept = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
    filtered = torch.zeros_like(probs).scatter(-1, sorted_idx, kept)
    total = filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return filtered / total


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Draw one next token per row from ``(B, V)`` next-token scores.

    ``temperature <= 0`` means greedy decoding: the argmax of each row, computed
    with ``keepdim=True`` so the result is ``(B, 1)`` and can be concatenated to
    the token history.  Otherwise the scores are divided by the temperature,
    turned into probabilities, optionally filtered by ``top_k``/``top_p``, and
    sampled with ``torch.multinomial``.  Seed PyTorch yourself for reproducible
    draws.

    Returns:
        ``(B, 1)`` int64 tensor of vocabulary indices.

    Raises:
        ValueError: for a non-2-D ``logits`` tensor, or an invalid ``k``/``p``.
    """
    if not isinstance(logits, torch.Tensor):
        raise ValueError(f"expected a torch.Tensor, got {type(logits).__name__}")
    if logits.ndim != 2:
        raise ValueError(f"expected a (B, V) tensor, got shape {tuple(logits.shape)}")
    scaling = _check_number(temperature, "temperature")
    if scaling <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    probs = torch.softmax(apply_temperature(logits, scaling), dim=-1)
    if top_k is not None:
        probs = top_k_filter(probs, top_k)
    if top_p is not None:
        probs = top_p_filter(probs, top_p)
    return torch.multinomial(probs, num_samples=1)
