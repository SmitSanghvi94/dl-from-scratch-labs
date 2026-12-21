"""Batch packing and padding-aware batched generation (M10.2).

The lesson notebook ``10_deployment/m10_02_batching_throughput.ipynb`` builds both
functions inline, one measured step at a time, before this cleaned-up copy is
imported.  ``INTERFACES.md`` fixes the public surface: ``left_pad_batch`` pads
ragged id lists into a rectangular tensor plus a boolean mask, and
``batched_generate`` decodes a list of prompts a batch at a time and returns one
decoded string per prompt.

Design notes
------------
* **Pads go on the left.**  A decoder reads its next token from the *last*
  column.  Left padding keeps every row's newest real token in that column, so a
  single logits slice serves the whole batch.  Right padding would put a pad
  there and make the model continue the padding instead of the prompt.
* **The mask says which tokens are real.**  ``left_pad_batch`` returns a
  ``(B, Tmax)`` boolean mask whose ``True`` entries are real tokens.  That is the
  convention used by this course and by ``torch.nn``'s
  ``key_padding_mask``-style APIs; some textbooks publish the opposite
  convention (``True`` = padded), so read a mask before trusting it.
* **The model owns the padding arithmetic.**  ``batched_generate`` passes
  ``attention_mask`` to the model and nothing else.  A padding-aware model must
  ignore padded keys, zero the attention output of padded query rows, and derive
  each token's *real* position from the mask rather than from its column index.
  The notebook's stand-in model does exactly that, and its logits for the last
  real position of a padded row match the logits of the same row decoded without
  padding.
* **Rows finish independently.**  When a row emits the end-of-text token it is
  pinned to the pad token for the remaining steps, which keeps the batch
  rectangular while the decoded answer simply stops.  This is the book's regular
  batched helper; dropping finished rows from the compute batch is a further
  optimization (the early-stop variant) that changes performance, not answers.
* **Chunking must not change answers.**  Prompts are processed in chunks of
  ``batch_size`` and the results are flattened in the original order, so
  ``batch_size=1`` and ``batch_size=64`` agree token for token under greedy
  decoding.  With ``temperature > 0`` the draws depend on how many rows share a
  sampling call, so only the greedy contract is batch-size invariant.

The module is verified against the notebook's inline functions by the notebook's
final library-check cells.
"""

from __future__ import annotations

import torch

from from_scratch_lib.book2.sampling import sample_next_token

__all__ = ["batched_generate", "left_pad_batch"]


def _token_to_id(tokenizer: object, token: str) -> int | None:
    """Return the id of *token* in *tokenizer*, or ``None`` when it is unknown."""
    getter = getattr(tokenizer, "token_to_id", None)
    if getter is None:
        return None
    try:
        token_id = getter(token)
    except (KeyError, ValueError):
        return None
    return None if token_id is None else int(token_id)


def _resolve_pad_token_id(tokenizer: object) -> int:
    """Pick the pad id: the tokenizer's own attribute, else end-of-text, else 0."""
    attribute = getattr(tokenizer, "pad_token_id", None)
    if attribute is not None:
        return int(attribute)
    end_of_text = _token_to_id(tokenizer, "<|endoftext|>")
    return 0 if end_of_text is None else end_of_text


def _encode(tokenizer: object, text: str) -> list[int]:
    """Encode one prompt into a plain list of ints (accepts the ``.ids`` object)."""
    encoding = tokenizer.encode(text)  # type: ignore[attr-defined]
    ids = getattr(encoding, "ids", encoding)
    return [int(token) for token in ids]


def left_pad_batch(
    sequences: list[list[int]],
    pad_token_id: int,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ragged id lists into a rectangular batch, pads on the left.

    Args:
        sequences: One list of token ids per row.  Rows may have different
            lengths; every row must contain at least one id.
        pad_token_id: Id written into the extra leading slots.  Any id works as
            long as the model never attends to it; end-of-text is the usual
            choice because every vocabulary already contains it.
        device: Device the two returned tensors are allocated on.

    Returns:
        ``(ids, attention_mask)`` where ``ids`` is ``(B, Tmax)`` ``torch.int64``
        with each row right-aligned (token order preserved) and
        ``attention_mask`` is ``(B, Tmax)`` ``torch.bool`` with ``True`` on real
        tokens and ``False`` on the padding slots.

    Raises:
        ValueError: if ``sequences`` is empty, if any row is empty, or if
            ``pad_token_id`` is not integer-like.
    """
    if not isinstance(sequences, (list, tuple)) or len(sequences) == 0:
        raise ValueError(f"sequences must contain at least one row, got {sequences!r}")
    try:
        pad_id = int(pad_token_id)
    except (TypeError, ValueError) as error:
        raise ValueError(f"pad_token_id must be an integer, got {pad_token_id!r}") from error
    for row, sequence in enumerate(sequences):
        if len(sequence) == 0:
            raise ValueError(f"row {row} is empty; every row needs at least one real token")

    max_len = max(len(sequence) for sequence in sequences)
    ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.bool, device=device)
    for row, sequence in enumerate(sequences):
        try:
            filled = torch.tensor([int(token) for token in sequence], dtype=torch.long, device=device)
        except (TypeError, ValueError) as error:
            raise ValueError(f"row {row} must be a sequence of token ids, got {sequence!r}") from error
        # Right-align the row: pads occupy [0, max_len - n) and the real tokens
        # land in [max_len - n, max_len), so column max_len - 1 is always real.
        ids[row, max_len - len(sequence):] = filled
        attention_mask[row, max_len - len(sequence):] = True
    return ids, attention_mask


@torch.no_grad()
def _generate_rows(
    model: torch.nn.Module,
    ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eos_id: int | None,
    pad_id: int,
) -> list[list[int]]:
    """Decode one padded batch and return the generated ids of every row."""
    generated: list[list[int]] = [[] for _ in range(ids.shape[0])]
    finished = [False] * ids.shape[0]
    for _ in range(max_new_tokens):
        logits = model(ids, attention_mask=attention_mask)
        next_ids = sample_next_token(logits[:, -1], temperature=temperature, top_p=top_p).squeeze(-1)
        for row, token in enumerate(next_ids.tolist()):
            if finished[row]:
                continue
            if eos_id is not None and token == eos_id:
                finished[row] = True
                continue
            generated[row].append(token)
        done = torch.tensor(finished, device=ids.device)
        # Finished rows keep emitting the pad id so the columns stay aligned;
        # their stored ids are already complete and are never extended again.
        next_ids = torch.where(done, torch.full_like(next_ids, pad_id), next_ids)
        ids = torch.cat([ids, next_ids.unsqueeze(-1)], dim=1)
        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones((ids.shape[0], 1), dtype=torch.bool, device=ids.device),
            ],
            dim=1,
        )
        if all(finished):
            break
    return generated


@torch.no_grad()
def batched_generate(
    model: torch.nn.Module,
    tokenizer: object,
    prompts: list[str],
    *,
    batch_size: int = 4,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    device: str | torch.device = "cpu",
) -> list[str]:
    """Generate one answer per prompt, decoding ``batch_size`` prompts at a time.

    The prompts are split into consecutive chunks, each chunk is left-padded with
    :func:`left_pad_batch` and decoded together, and the decoded answers are
    returned in the original prompt order.  A row stops when it emits the
    tokenizer's ``<|endoftext|>`` token; the end-of-text token itself is not part
    of the returned string.

    The model contract is ``model(ids, attention_mask=mask) -> (B, T, V)`` logits
    with ``mask`` shaped ``(B, T)`` and ``True`` on real tokens.  A padding-aware
    model ignores padded keys, zeroes padded query rows, and derives position
    offsets from the mask; the notebook's stand-in satisfies all three, and its
    padded logits equal the unpadded logits to float rounding.

    Args:
        model: Next-token model accepting ``attention_mask``; it must already be
            on ``device`` and in evaluation mode.
        tokenizer: Tokenizer with ``tokenizers.Tokenizer``'s surface:
            ``encode(text)`` returning an object with ``.ids``, ``decode(ids)``,
            and ``token_to_id(token)``.  The pad id is ``tokenizer.pad_token_id``
            when that attribute exists, else the ``<|endoftext|>`` id, else 0.
        prompts: Prompt strings, decoded independently of each other.
        batch_size: Number of prompts decoded together; one chunk per call.
        max_new_tokens: Upper bound on generated tokens per row.
        temperature: ``0`` means greedy argmax; positive values sample from the
            temperature-scaled distribution.
        top_p: Nucleus threshold used only when sampling.
        device: Device the batch tensors are created on.

    Returns:
        A ``list[str]`` of length ``len(prompts)`` in the same order.

    Raises:
        ValueError: if ``prompts`` is not a list, if ``batch_size`` or
            ``max_new_tokens`` is smaller than one, or if ``temperature``/
            ``top_p`` is not a real number in range.
    """
    if not isinstance(prompts, (list, tuple)):
        raise ValueError(f"prompts must be a list of strings, got {type(prompts).__name__}")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size!r}")
    if int(max_new_tokens) < 1:
        raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens!r}")
    if len(prompts) == 0:
        return []

    pad_id = _resolve_pad_token_id(tokenizer)
    eos_id = _token_to_id(tokenizer, "<|endoftext|>")
    answers: list[str] = []
    for start in range(0, len(prompts), int(batch_size)):
        chunk = prompts[start:start + int(batch_size)]
        encoded = [_encode(tokenizer, prompt) for prompt in chunk]
        chunk_ids, chunk_mask = left_pad_batch(encoded, pad_id, device=device)
        rows = _generate_rows(
            model,
            chunk_ids,
            chunk_mask,
            int(max_new_tokens),
            temperature,
            top_p,
            eos_id,
            pad_id,
        )
        answers.extend(tokenizer.decode(row) for row in rows)  # type: ignore[attr-defined]
    return answers
