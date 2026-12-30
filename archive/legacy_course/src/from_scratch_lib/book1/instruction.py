"""Instruction-tuning data: prompt formatting, pretokenised items, padded batches.

Instruction fine-tuning changes the *shape* of the training data, not the model.
Instead of predicting the next token of arbitrary text, the model is shown a
written request and taught to continue it with a helpful answer, so every example
is a prompt-response pair rendered through one fixed template.  Two problems
follow, and this module keeps the reusable solution to each:

* :class:`InstructionDataset` turns JSON-style entries into the integer ids the
  model reads.  It renders the prompt with :func:`format_prompt`, renders the
  answer with :func:`format_response`, and appends exactly one end-of-text id so
  the model can learn where a response stops.  The expensive tokenisation happens
  once in ``__init__``; indexing is then a list lookup, which is what lets a
  ``DataLoader`` shuffle rows every epoch without re-tokenising anything.
  Each item is the pair ``(prompt_ids, full_ids)``: the prompt alone (needed to
  mask prompt lanes and to slice a generated response off) and the complete
  prompt + response + end-of-text sequence.
* :func:`custom_collate_fn` turns a list of those pairs into the two rectangular
  tensors a forward pass needs.  It pads only to the longest member of *this*
  batch — dynamic padding — so a batch of short answers does not pay for the
  longest answer in the dataset.  It then builds the shifted targets and replaces
  the positions the loss must ignore (padding beyond the first end-of-text, and
  the prompt lanes) with ``ignore_index``.

Why mask at all?  A padded rectangle contains positions that are not real data:
the pad id repeated to the right edge, and prompt positions whose only "correct"
answer is the text the user already typed.  Grading those positions teaches the
model to copy instructions and to emit padding, so they are replaced by a value
that :func:`torch.nn.functional.cross_entropy` skips.  The default ``-100`` is
PyTorch's own default ``ignore_index``, which is why the collate function and the
loss function agree without extra translation.

The notebook that teaches these pieces builds the same logic inline first, then
asserts on a seeded batch that this module produces byte-for-byte identical
tensors.

Contract (see ``INTERFACES.md``): ``InstructionDataset.__getitem__`` returns
``(prompt_ids, full_ids)`` where ``full_ids = prompt + response + <|endoftext|>``;
``custom_collate_fn`` pads to the batch maximum, masks prompt and trailing pad
positions with ``ignore_index``, truncates to ``allowed_max_length``, and moves
both tensors to ``device``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

__all__ = [
    "DEFAULT_PAD_TOKEN_ID",
    "EOS_TOKEN",
    "InstructionDataset",
    "custom_collate_fn",
    "format_prompt",
    "format_response",
]

#: The end-of-text string of the GPT-2 vocabulary; it doubles as the pad id.
EOS_TOKEN: str = "<|endoftext|>"

#: GPT-2's ``<|endoftext|>`` id, the pad token in the real pipeline.
DEFAULT_PAD_TOKEN_ID: int = 50256

#: Shared opening line of every prompt, so the model recognises the task shape.
PREAMBLE: str = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request."
)

#: Header that turns the instruction (plus optional context) into the prompt.
INSTRUCTION_HEADER: str = "### Instruction:"

#: Header that introduces the optional context section.
INPUT_HEADER: str = "### Input:"

#: The prefix of the answer section, including the two blank lines before it.
RESPONSE_PREFIX: str = "\n\n### Response:\n"

#: Every entry handed to :class:`InstructionDataset` must carry these string keys.
_REQUIRED_KEYS: tuple[str, ...] = ("instruction", "input", "output")


def format_prompt(entry: Mapping[str, Any]) -> str:
    """Render one dataset entry as the prompt the model is conditioned on.

    The prompt is the preamble, the instruction, and — only when the entry has a
    non-empty ``input`` — an extra section holding that context.  Empty context
    must *not* produce an empty ``### Input:`` section: an empty header teaches
    the model that the section may be meaningless, and it also wastes tokens on
    every entry that has no context at all.

    Args:
        entry: A mapping with at least ``"instruction"`` and ``"input"`` string
            keys.  ``"output"`` is not read here but is required by the dataset.

    Returns:
        The prompt text, ending with the instruction or context body, ready for
        :func:`format_response` to be appended.

    Raises:
        ValueError: If *entry* is not a mapping, or ``instruction``/``input`` are
            missing or not strings.
    """
    if not isinstance(entry, Mapping):
        raise ValueError(
            "entry must be a mapping with 'instruction', 'input', and 'output' keys, "
            f"got {type(entry).__name__}"
        )
    for key in ("instruction", "input"):
        if key not in entry:
            raise ValueError(f"entry is missing required key {key!r}")
        if not isinstance(entry[key], str):
            raise ValueError(f"entry[{key!r}] must be a string, got {type(entry[key]).__name__}")

    prompt = f"{PREAMBLE}\n\n{INSTRUCTION_HEADER}\n{entry['instruction']}"
    if entry["input"]:
        prompt += f"\n\n{INPUT_HEADER}\n{entry['input']}"
    return prompt


def format_response(entry: Mapping[str, Any]) -> str:
    """Render one dataset entry as the answer section the model must learn.

    The returned text starts with ``RESPONSE_PREFIX`` — the two blank lines and
    the ``### Response:`` header — because that is exactly what the model has to
    generate when it is given only :func:`format_prompt`.  Training on the answer
    alone would leave the model unable to open the section.

    Args:
        entry: A mapping whose ``"output"`` value is the target answer.

    Returns:
        ``"\\n\\n### Response:\\n" + entry["output"]``.

    Raises:
        ValueError: If *entry* is not a mapping, or ``output`` is missing or not a
            string.
    """
    if not isinstance(entry, Mapping):
        raise ValueError(
            "entry must be a mapping with 'instruction', 'input', and 'output' keys, "
            f"got {type(entry).__name__}"
        )
    if "output" not in entry:
        raise ValueError("entry is missing required key 'output'")
    if not isinstance(entry["output"], str):
        raise ValueError(
            f"entry['output'] must be a string, got {type(entry['output']).__name__}"
        )
    return f"{RESPONSE_PREFIX}{entry['output']}"


def _validate_entries(data: Any) -> list[dict[str, str]]:
    """Return *data* as a list of three-key string dictionaries.

    Raises:
        ValueError: If *data* is not a non-empty sequence of mappings, or if any
            entry is missing one of the required keys or holds a non-string value.
    """
    if isinstance(data, (str, bytes)) or not isinstance(data, Sequence):
        raise ValueError(
            "data must be a non-empty sequence of instruction entries, "
            f"got {type(data).__name__}"
        )
    if len(data) == 0:
        raise ValueError("data must contain at least one instruction entry")
    entries: list[dict[str, str]] = []
    for index, entry in enumerate(data):
        if not isinstance(entry, Mapping):
            raise ValueError(f"entry {index} must be a mapping, got {type(entry).__name__}")
        missing = [key for key in _REQUIRED_KEYS if key not in entry]
        if missing:
            raise ValueError(f"entry {index} is missing required keys {missing}")
        for key in _REQUIRED_KEYS:
            if not isinstance(entry[key], str):
                raise ValueError(
                    f"entry {index}[{key!r}] must be a string, "
                    f"got {type(entry[key]).__name__}"
                )
        entries.append({key: entry[key] for key in _REQUIRED_KEYS})
    return entries


def _resolve_eot_id(tokenizer: Any) -> int:
    """Return the single end-of-text id *tokenizer* assigns to ``<|endoftext|>``.

    The dataset has to append that id to every sequence, but the two tokenizers in
    this course expose it differently: the word-level tokenizer simply has
    ``<|endoftext|>`` in its vocabulary, while GPT-2's BPE encoding refuses
    special tokens unless they are explicitly allowed.  A tokenizer may also
    advertise the id directly as ``eot_id``, which is the cheapest option.

    Raises:
        ValueError: If *tokenizer* has no ``encode``, cannot encode
            ``<|endoftext|>``, or maps it to something other than exactly one id.
    """
    explicit = getattr(tokenizer, "eot_id", None)
    if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit >= 0:
        return explicit
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise ValueError(
            "tokenizer must expose encode(text) -> list[int], "
            f"got {type(tokenizer).__name__}"
        )
    try:
        ids = list(encode(EOS_TOKEN))
    except (ValueError, KeyError):
        # GPT-2's encoding rejects special tokens unless they are allowed.
        try:
            ids = list(encode(EOS_TOKEN, allowed_special={EOS_TOKEN}))
        except TypeError as error:
            raise ValueError(
                "tokenizer cannot encode the end-of-text token "
                f"{EOS_TOKEN!r}; add it to the vocabulary or expose eot_id"
            ) from error
    if len(ids) != 1:
        raise ValueError(
            f"tokenizer must map {EOS_TOKEN!r} to exactly one id, got {ids}; "
            "pass a tokenizer that keeps it as a single token or expose eot_id"
        )
    return int(ids[0])


class InstructionDataset(torch.utils.data.Dataset):
    """A pretokenised view of instruction-response pairs.

    Construction renders and tokenises every entry once, so epoch 2 costs no more
    than epoch 1 and padding decisions cannot drift with batch composition.
    Indexing returns two plain Python lists, not tensors, because different items
    have different lengths: turning them into a rectangle is the collate
    function's job, and doing it here would force one global width.

    Args:
        data: A non-empty sequence of mappings.  Each one must have string keys
            ``instruction``, ``input`` (``""`` when there is no context), and
            ``output``.  This is the shape of the JSON instruction datasets used
            in the course.
        tokenizer: Anything with ``encode(text) -> list[int]``.  The end-of-text
            id is taken from ``tokenizer.eot_id`` when present, otherwise by
            encoding ``<|endoftext|>``.

    Raises:
        ValueError: If *data* is empty or malformed, or if the tokenizer cannot
            provide a single end-of-text id.
    """

    def __init__(self, data: list[dict], tokenizer) -> None:
        self.entries = _validate_entries(data)
        self.tokenizer = tokenizer
        self.eot_id = _resolve_eot_id(tokenizer)
        self.prompt_ids: list[list[int]] = [
            [int(token_id) for token_id in tokenizer.encode(format_prompt(entry))]
            for entry in self.entries
        ]
        self.full_ids: list[list[int]] = [
            prompt + [int(token_id) for token_id in tokenizer.encode(format_response(entry))]
            + [self.eot_id]
            for prompt, entry in zip(self.prompt_ids, self.entries, strict=True)
        ]

    def __len__(self) -> int:
        """Number of instruction-response pairs in the dataset."""
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        """Return ``(prompt_ids, full_ids)`` for item *idx*, as fresh lists.

        Copies are returned on purpose: a collate function pads in place, and
        handing out the stored lists would let one batch mutate the dataset for
        every later epoch.

        Raises:
            IndexError: If *idx* is outside ``range(len(self))``.
        """
        return list(self.prompt_ids[idx]), list(self.full_ids[idx])


def _validate_collate_arguments(
    batch: Any,
    pad_token_id: Any,
    ignore_index: Any,
    allowed_max_length: Any,
) -> None:
    """Reject bad collate inputs before any tensor work starts.

    Raises:
        ValueError: naming the offending value for every invalid argument.
    """
    if isinstance(batch, (str, bytes)) or not isinstance(batch, Sequence):
        raise ValueError(
            "batch must be a non-empty sequence of (prompt_ids, full_ids) pairs, "
            f"got {type(batch).__name__}"
        )
    if len(batch) == 0:
        raise ValueError("batch must contain at least one (prompt_ids, full_ids) pair")
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int) or pad_token_id < 0:
        raise ValueError(
            f"pad_token_id must be a non-negative integer, got {pad_token_id!r}"
        )
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise ValueError(f"ignore_index must be an integer, got {ignore_index!r}")
    if isinstance(allowed_max_length, bool) or not isinstance(allowed_max_length, int):
        raise ValueError(
            f"allowed_max_length must be a positive integer, got {allowed_max_length!r}"
        )
    if allowed_max_length < 1:
        raise ValueError(
            f"allowed_max_length must be a positive integer, got {allowed_max_length}"
        )


def custom_collate_fn(
    batch,
    pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
    ignore_index: int = -100,
    allowed_max_length: int = 1024,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble a list of ``(prompt_ids, full_ids)`` pairs into two batch tensors.

    Padding is **dynamic**: the width of the rectangle is one more than the
    longest ``full_ids`` in *batch*, not one more than the longest sequence in the
    dataset.  The extra column exists so that the shifted targets keep a final
    position — each row is padded to ``width``, the input tensor keeps
    ``width - 1`` of those columns, and the target tensor keeps the last
    ``width - 1``.  In other words ``inputs[b, t] = full[b, t]`` and
    ``targets[b, t] = full[b, t + 1]``, the same one-token shift that pretraining
    used.

    Two kinds of target position are then replaced by *ignore_index*:

    * **Trailing padding.**  Every pad id after the first one in a row is not a
      prediction the model should make.  The first end-of-text id is kept: it is
      the signal that the answer is finished, and the model may only emit it if
      it was graded on it.
    * **Prompt lanes.**  ``targets[b, t]`` predicts ``full_ids[b, t + 1]``, so
      positions ``0 .. len(prompt_ids) - 2`` describe tokens the caller already
      supplied.  Masking them aims the loss at the answer, which is the optional
      "instruction masking" variant of the chapter.

    Args:
        batch: Non-empty sequence of ``(prompt_ids, full_ids)`` pairs, usually
            items of :class:`InstructionDataset`.  Ids are Python integers or a
            sequence of them; a 1-D integer tensor also works.
        pad_token_id: Id appended to reach the batch width.  It must be a valid
            id for the model that reads the batch; the default ``50256`` is
            GPT-2's ``<|endoftext|>`` and is wrong for a toy vocabulary.
        ignore_index: Value written into target positions the loss must skip.
            It must lie outside the model's vocabulary — ``-100`` is PyTorch's
            default for ``cross_entropy`` for exactly this reason.
        allowed_max_length: Hard cap on the returned width.  Rows longer than the
            cap are truncated from the end, which is what keeps a batch inside a
            model's context window.
        device: Device the returned tensors are moved to.

    Returns:
        ``(inputs, targets)``, both ``int64`` tensors of shape
        ``(len(batch), min(batch_width - 1, allowed_max_length))`` on *device*.

    Raises:
        ValueError: If *batch* is empty or malformed, if an id list is not a
            sequence of integers, if a prompt is longer than its full sequence,
            if a numeric argument is invalid, or if *device* is not a valid device
            specification.
    """
    _validate_collate_arguments(batch, pad_token_id, ignore_index, allowed_max_length)
    rows: list[tuple[list[int], list[int]]] = []
    for index, item in enumerate(batch):
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            raise ValueError(
                f"batch item {index} must be a (prompt_ids, full_ids) pair, "
                f"got {item!r}"
            )
        prompt_ids, full_ids = list(item[0]), list(item[1])
        if len(prompt_ids) > len(full_ids):
            raise ValueError(
                f"batch item {index} has {len(prompt_ids)} prompt ids but only "
                f"{len(full_ids)} full ids; full_ids must contain the prompt"
            )
        rows.append((prompt_ids, full_ids))
    try:
        resolved_device = torch.device(device)
    except (RuntimeError, TypeError) as error:
        raise ValueError(
            f"device must be a torch device or device string, got {device!r}"
        ) from error

    batch_max_length = max(len(full_ids) for _, full_ids in rows) + 1
    inputs_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    for prompt_ids, full_ids in rows:
        padded = full_ids + [pad_token_id] * (batch_max_length - len(full_ids))
        inputs = torch.tensor(padded[:-1], dtype=torch.long)
        targets = torch.tensor(padded[1:], dtype=torch.long)
        # Keep the first end-of-text id; it is the stop signal the model must learn.
        pad_positions = torch.nonzero(targets == pad_token_id).flatten()
        if pad_positions.numel() > 1:
            targets[pad_positions[1:]] = ignore_index
        # Mask the prompt lanes; the last prompt position already predicts answer token 0.
        targets[: max(len(prompt_ids) - 1, 0)] = ignore_index
        inputs_list.append(inputs[:allowed_max_length])
        targets_list.append(targets[:allowed_max_length])

    inputs_tensor = torch.stack(inputs_list).to(resolved_device)
    targets_tensor = torch.stack(targets_list).to(resolved_device)
    return inputs_tensor, targets_tensor
