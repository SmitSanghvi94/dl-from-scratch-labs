"""Score completions with token log probabilities (M9.5: Log Probabilities and Self-Refinement).

The notebook ``09_reasoning_rl/m09_05_logprob_refinement.ipynb`` derives every
function here one arithmetic step at a time; this module is the cleaned-up, typed
version of the same code, and its public surface is fixed by ``INTERFACES.md``:

* ``token_logprobs`` turns a model's ``(B, T, V)`` next-token logits into the
  teacher-forced log probability of every actual next token, ``(B, T - 1)``.
* ``sequence_logprob`` sums those values over the tokens of a completion that
  follows a prompt, which is the model-assigned log probability of that
  completion.
* ``sequence_entropy`` reports how spread out one next-token distribution is, in
  nats; a confident position has low entropy, a flat one has high entropy.
* ``score_completion`` packages the total log probability, the completion length,
  and the length-normalized perplexity into one dictionary.

Two design notes.  First, scores are reported for the *given* tokens: nothing here
samples or generates, so a score describes how strongly the model prefers a
sequence it has already seen.  Second, the log-space arithmetic is not a
convenience — multiplying hundreds of probabilities underflows to exactly ``0.0``
in ``float32``, while summing their logarithms stays in a normal numeric range.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__all__ = ["token_logprobs", "sequence_logprob", "sequence_entropy", "score_completion"]

#: Any score below this would make ``math.exp`` overflow in ``score_completion``.
_MAX_EXPONENT = 700.0


def _as_batched_ids(input_ids: object, device: str | torch.device) -> torch.Tensor:
    """Return ``input_ids`` as an integer ``(B, T)`` tensor on ``device``.

    Raises:
        ValueError: if the ids are not a 2-D integer tensor with ``T >= 2``.
    """
    try:
        ids = torch.as_tensor(input_ids, device=device)
    except (TypeError, ValueError, RuntimeError) as exc:  # ragged or non-numeric input
        raise ValueError(
            f"input_ids must be a 2-D tensor of token ids, got {input_ids!r}"
        ) from exc
    if ids.is_floating_point() or ids.dtype == torch.bool:
        raise ValueError(f"input_ids must hold integer token ids, got dtype {ids.dtype}")
    if ids.ndim != 2:
        raise ValueError(f"input_ids must have shape (B, T), got shape {tuple(ids.shape)}")
    if ids.shape[1] < 2:
        raise ValueError(
            f"input_ids needs at least two positions to have a next token, got T={ids.shape[1]}"
        )
    ids = ids.to(dtype=torch.long)
    if int(ids.min()) < 0:
        raise ValueError(f"token ids must be non-negative, got {int(ids.min())}")
    return ids


def _as_flat_ids(ids: object, device: str | torch.device, *, name: str) -> torch.Tensor:
    """Return ``ids`` as a non-empty integer ``(T,)`` tensor on ``device``."""
    try:
        flat = torch.as_tensor(ids, device=device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must be a 1-D tensor of token ids, got {ids!r}") from exc
    if flat.is_floating_point() or flat.dtype == torch.bool:
        raise ValueError(f"{name} must hold integer token ids, got dtype {flat.dtype}")
    if flat.ndim != 1:
        raise ValueError(f"{name} must have shape (T,), got shape {tuple(flat.shape)}")
    if flat.numel() == 0:
        raise ValueError(f"{name} must contain at least one token id")
    flat = flat.to(dtype=torch.long)
    if int(flat.min()) < 0:
        raise ValueError(f"{name} must hold non-negative token ids, got {int(flat.min())}")
    return flat


def _checked_logits(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Validate a model's ``(B, T, V)`` logits against the ids that produced them."""
    if not isinstance(logits, torch.Tensor):
        raise ValueError(f"model must return a tensor of logits, got {type(logits).__name__}")
    if logits.ndim != 3:
        raise ValueError(f"model logits must have shape (B, T, V), got {tuple(logits.shape)}")
    if logits.shape[:2] != ids.shape:
        raise ValueError(
            "model logits must match the ids' (B, T) prefix, got "
            f"logits {tuple(logits.shape)} for ids {tuple(ids.shape)}"
        )
    if int(ids.max()) >= logits.shape[-1]:
        raise ValueError(
            f"token id {int(ids.max())} is outside the model vocabulary of {logits.shape[-1]}"
        )
    return logits


@torch.no_grad()
def token_logprobs(model, input_ids, *, device="cpu") -> torch.Tensor:
    """Return ``(B, T - 1)`` log probabilities of each actual next token.

    Position ``t`` of the result is ``log p(input_ids[b, t + 1] | input_ids[b, :t + 1])``:
    the model reads the prefix and the score belongs to the token that came next.
    Nothing is sampled; the given ids are simply scored as they are.

    Args:
        model: Callable mapping ``(B, T)`` ids to ``(B, T, V)`` next-token logits.
        input_ids: ``(B, T)`` integer token ids, ``T >= 2``.
        device: Device the ids are placed on; the model is assumed to live there.

    Raises:
        ValueError: if the ids or the returned logits have unusable shapes/dtypes.
    """
    ids = _as_batched_ids(input_ids, device)
    try:
        logits = model(ids)
    except IndexError as exc:  # an embedding table is the usual place this surfaces
        raise ValueError(
            f"model cannot embed token id {int(ids.max())}; ids must lie inside the "
            "model's vocabulary"
        ) from exc
    logits = _checked_logits(logits, ids)
    log_probs = F.log_softmax(logits[:, :-1], dim=-1)
    targets = ids[:, 1:].unsqueeze(-1)
    return log_probs.gather(-1, targets).squeeze(-1)


@torch.no_grad()
def sequence_logprob(model, prompt_ids, completion_ids, *, device="cpu") -> torch.Tensor:
    """Return the total log probability of ``completion_ids`` after ``prompt_ids``.

    The prompt is context only: its own tokens are scored by the model but excluded
    from the returned sum, so the value answers "how likely was this completion,
    given the prompt?" rather than "how likely was the whole string?".

    Args:
        model: Callable mapping ``(B, T)`` ids to ``(B, T, V)`` next-token logits.
        prompt_ids: ``(P,)`` integer token ids that condition the completion.
        completion_ids: ``(C,)`` integer token ids to score, ``C >= 1``.
        device: Device the ids are placed on; the model is assumed to live there.

    Returns:
        A 0-dim tensor: the sum of the completion's per-token log probabilities.

    Raises:
        ValueError: if either id vector is empty, not 1-D, or not integral.
    """
    prompt = _as_flat_ids(prompt_ids, device, name="prompt_ids")
    completion = _as_flat_ids(completion_ids, device, name="completion_ids")
    full = torch.cat([prompt, completion]).unsqueeze(0)
    per_token = token_logprobs(model, full, device=device)[0]
    # Full position P - 1 predicts the completion's first token, so the slice starts there.
    return per_token[prompt.shape[0] - 1 :].sum()


def sequence_entropy(logits) -> torch.Tensor:
    """Return ``(B,)`` Shannon entropy in nats of each row of next-token logits.

    Entropy is computed from the softmax distribution itself, not from the logits,
    so it is invariant to adding a constant to a row.  A row that puts almost all
    mass on one token has entropy near ``0``; a uniform row over ``V`` tokens has
    entropy ``log(V)``.

    Args:
        logits: ``(B, V)`` next-token logits for one position per batch row.

    Raises:
        ValueError: if ``logits`` is not a 2-D tensor.
    """
    tensor = torch.as_tensor(logits)
    if tensor.ndim != 2:
        raise ValueError(f"logits must have shape (B, V), got shape {tuple(tensor.shape)}")
    log_probs = F.log_softmax(tensor, dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1)


@torch.no_grad()
def score_completion(model, prompt_ids, completion_ids, device="cpu") -> dict:
    """Score one completion and return ``{"logprob", "length", "perplexity"}``.

    ``logprob`` is the total log probability of the completion tokens (including
    any end-of-sequence id passed in), ``length`` is the number of those tokens,
    and ``perplexity`` is ``exp(-logprob / length)``: the per-token average
    surprisal turned back into a "number of roughly equiprobable choices".

    Args:
        model: Callable mapping ``(B, T)`` ids to ``(B, T, V)`` next-token logits.
        prompt_ids: ``(P,)`` integer token ids that condition the completion.
        completion_ids: ``(C,)`` integer token ids to score, ``C >= 1``.
        device: Device the ids are placed on; the model is assumed to live there.

    Returns:
        ``{"logprob": float, "length": int, "perplexity": float}``.

    Raises:
        ValueError: if either id vector is empty, not 1-D, or not integral.
    """
    completion = _as_flat_ids(completion_ids, device, name="completion_ids")
    total = float(sequence_logprob(model, prompt_ids, completion_ids, device=device))
    length = int(completion.numel())
    mean_logprob = total / length
    perplexity = math.exp(-mean_logprob) if -mean_logprob <= _MAX_EXPONENT else float("inf")
    return {"logprob": total, "length": length, "perplexity": perplexity}
