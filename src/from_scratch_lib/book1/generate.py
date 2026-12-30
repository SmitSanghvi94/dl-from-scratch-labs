"""Text generation for a decoder-only model: greedy by default, sampling on request.

``gpt.generate_text_simple`` already turns a language model into a text generator,
but it only ever takes the single most probable next token.  This module keeps that
loop and adds the two knobs the decoding lesson builds: **temperature** (how much
the probability scale is stretched or sharpened) and **top-k** (a hard limit on how
many candidates may be sampled).  It also handles an **end-of-sequence token**, so a
batch can stop generating meaningfully instead of running every row to the last
step.

One generation step is::

    idx (B, T) int64
      -> crop to the last context_size ids        (B, min(T, context_size))
      -> forward pass                             (B, T_cond, V) logits
      -> keep the last position                   (B, V)
      -> top-k filter (only for sampling)         (B, V)  all but k entries are -inf
      -> temperature scaling + softmax            (B, V)  probabilities
      -> multinomial / argmax                     (B, 1)  the new id
      -> append, pad finished rows with eos_id     (B, T + 1)

Design notes
-----------
* **Greedy is the default.**  ``temperature=0.0`` means "pick the argmax", which is
  exactly the behaviour of :func:`from_scratch_lib.book1.gpt.generate_text_simple`.
  A positive temperature switches on sampling; a *negative* one is treated the same
  as zero, because dividing by a non-positive number produces ``inf`` or ``nan``
  probabilities and no useful statistic.
* **Top-k is a sampling filter only.**  Taking the ``k`` largest logits and setting
  the rest to ``-inf`` cannot change which logit is largest, so a greedy call does
  not need it.  The filter runs before the temperature divide; both orders select
  the same candidates, because dividing by a positive number preserves order.
* **Finished rows are padded, not dropped.**  A single ``eos_id`` hit in a batch
  must not silently truncate the other rows.  Once a row emits ``eos_id`` it is
  marked finished, and every later step writes ``eos_id`` into that row while the
  remaining rows keep sampling.  A caller can therefore find each row's real end by
  locating its first ``eos_id``; the return shape is always exact.

The module matches the contract in ``INTERFACES.md`` and is verified against the
notebook's inline implementation on a seeded tensor.
"""

from __future__ import annotations

import math

import torch

__all__ = ["generate"]


def _validate_arguments(
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float,
    top_k: int | None,
    eos_id: int | None,
) -> None:
    """Reject bad generation arguments before any tensor work happens.

    Raises:
        ValueError: naming the offending value for every invalid argument.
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
    if not isinstance(temperature, (int, float)) or not math.isfinite(float(temperature)):
        raise ValueError(f"temperature must be a finite number, got {temperature!r}")
    if top_k is not None:
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError(f"top_k must be an integer or None, got {top_k!r}")
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")
    if eos_id is not None:
        if not isinstance(eos_id, int) or isinstance(eos_id, bool):
            raise ValueError(f"eos_id must be an integer or None, got {eos_id!r}")
        if eos_id < 0:
            raise ValueError(f"eos_id must be non-negative, got {eos_id}")


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Extend *idx* by up to *max_new_tokens* tokens chosen from the model's logits.

    The loop repeats one step ``max_new_tokens`` times.  Each step feeds the last
    ``context_size`` ids of the running sequence through *model*, keeps the logits
    of the final position, and turns them into one new id:

    * ``temperature <= 0`` takes the argmax, so the same prompt always yields the
      same continuation.
    * ``temperature > 0`` divides the logits by the temperature, applies softmax,
      and draws one id with :func:`torch.multinomial`.  Larger temperatures flatten
      the distribution (more surprising tokens), smaller ones sharpen it (closer to
      greedy).
    * ``top_k`` (when not ``None``) keeps only the ``k`` largest logits and sets the
      rest to ``-inf`` before the softmax, so no token outside the top ``k`` can be
      sampled.  A ``k`` larger than the vocabulary keeps every entry, so it is
      equivalent to no filter.
    * ``eos_id`` (when not ``None``) marks a row finished the moment it emits that
      id; later steps write ``eos_id`` into that row while other rows continue.
      Without it the loop always appends exactly ``max_new_tokens`` ids.

    Args:
        model: A callable returning ``(B, T, V)`` logits from ``(B, T)`` ids, in
            evaluation mode (dropout off) if it has any.
        idx: ``(B, T)`` seed token ids.  The batch rows are generated independently
            but advance in lockstep.
        max_new_tokens: Number of steps to run; ``0`` returns the prompt unchanged.
        context_size: Window length to crop to.  It must not exceed the model's
            ``context_length`` (checked when the model exposes that attribute).
        temperature: Sampling temperature.  ``0.0`` (the default) is greedy;
            values in ``(0, 1)`` sharpen, values above ``1`` flatten.
        top_k: Optional cap on the number of candidate tokens for sampling.
        eos_id: Optional end-of-sequence id used to stop and pad individual rows.

    Returns:
        ``(B, T + max_new_tokens)`` ``int64`` ids on the same device as *idx*.  The
        prompt occupies the first ``T`` columns; finished rows hold ``eos_id`` from
        their first hit onward.

    Raises:
        ValueError: if ``max_new_tokens`` is negative, ``context_size`` is smaller
            than 1 (or larger than the model's window), ``idx`` is not a 2-D
            integer tensor, ``temperature`` is not a finite number, ``top_k`` is
            not a positive integer, or ``eos_id`` is negative.
    """
    _validate_arguments(idx, max_new_tokens, context_size, temperature, top_k, eos_id)
    if hasattr(model, "context_length") and context_size > int(model.context_length):
        raise ValueError(
            f"context_size {context_size} exceeds the model's context_length "
            f"{int(model.context_length)}"
        )

    idx = idx.to(torch.long)
    finished = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
    negative_infinity = torch.tensor(float("-inf"), dtype=torch.float32, device=idx.device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits = model(idx_cond)[:, -1, :].float()

        if top_k is not None and temperature > 0.0:
            k = min(top_k, logits.shape[-1])
            top_logits, _ = torch.topk(logits, k, dim=-1)
            # Keep the k-th largest logit and everything above it; the rest gets
            # -inf, which softmax turns into exactly 0 probability.
            min_val = top_logits[:, -1:]
            logits = torch.where(logits < min_val, negative_infinity, logits)

        if temperature > 0.0:
            probabilities = torch.softmax(logits / temperature, dim=-1)
            idx_next = torch.multinomial(probabilities, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if eos_id is not None:
            # A finished row is overwritten with eos_id before the new-hit check,
            # so its padding and its first hit are both eos_id.
            idx_next = torch.where(
                finished.unsqueeze(1),
                torch.full_like(idx_next, eos_id),
                idx_next,
            )
            finished = finished | idx_next.squeeze(1).eq(eos_id)

        idx = torch.cat((idx, idx_next), dim=1)

    return idx
