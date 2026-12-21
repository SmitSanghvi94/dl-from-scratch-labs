"""Classification fine-tuning: a padded SMS dataset and output-head surgery.

A pretrained language model predicts the *next token* at every position.  Turning
it into a spam classifier is therefore two separate jobs, and this module holds
the reusable half of each:

* :class:`SpamDataset` solves the batching problem.  Raw text messages have
  different lengths, but a batch must be a rectangle, so every message is encoded
  to ids, truncated to an agreed width, and padded to exactly that width.  The
  labels ``"ham"`` and ``"spam"`` become the integers ``0`` and ``1`` — the same
  move as turning words into token ids, one level up.
* :func:`replace_output_head` performs the surgery.  The output head maps the
  model's hidden width to the vocabulary (50,257 entries for GPT-2); a classifier
  needs one logit per class instead.  The function freezes the pretrained
  backbone, so the expensive part keeps its learned weights, and installs a fresh
  two-output linear layer as the only trainable component.

Both functions are deliberately offline: the dataset reads a local CSV and calls
whatever tokenizer object it is handed, and the head surgery touches no files.
The notebook that teaches them builds the same pieces inline first and then
asserts, on a seeded tensor, that this module agrees with what it built.

Contract (see ``INTERFACES.md``): CSV columns ``label``/``text`` with ``ham``/
``spam`` mapped to ``0``/``1``; items are ``(ids int64 [T], label int64 scalar)``;
``replace_output_head`` freezes the backbone and swaps ``out_head`` for a fresh
``nn.Linear(emb_dim, num_classes)``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch import nn

from from_scratch_lib.book1.gpt import GPTModel

__all__ = ["LABEL_TO_ID", "SpamDataset", "replace_output_head"]

#: The two class names of the SMS spam fixture and the integer each one encodes.
LABEL_TO_ID: dict[str, int] = {"ham": 0, "spam": 1}

#: Column names every classification CSV handed to :class:`SpamDataset` must have.
_REQUIRED_COLUMNS: tuple[str, ...] = ("label", "text")

#: GPT-2's ``<|endoftext|>`` id, reused as the padding id in the real pipeline.
DEFAULT_PAD_TOKEN_ID: int = 50256


class SpamDataset(torch.utils.data.Dataset):
    """A rectangular, label-encoded view of a text-message CSV.

    Construction does all the slow work once: it reads the CSV, encodes every
    message with *tokenizer*, decides the common width, then truncates and pads.
    Indexing afterwards is a cheap list lookup, so a ``DataLoader`` can shuffle
    rows freely without re-tokenizing anything.

    The common width is either given or taken from the longest message.  A
    validation or test split should be built with the *training* width passed
    explicitly: its own longest message may be shorter, and a batch assembled
    from two different widths would not stack.

    Args:
        csv_file: Path to a CSV with a ``label`` column (``"ham"``/``"spam"``) and
            a ``text`` column (the raw message).
        tokenizer: Anything with ``encode(text) -> list[int]``; the notebook uses
            a small word-level tokenizer offline and GPT-2's BPE tokenizer in the
            full configuration.
        max_length: Fixed number of ids per item.  ``None`` means "as many as the
            longest message needs".  Longer messages are truncated, shorter ones
            padded with *pad_token_id*.
        pad_token_id: Id appended to reach *max_length*.  It must be a valid id
            for the model that will read the batch; the default ``50256`` is
            GPT-2's ``<|endoftext|>`` and is therefore wrong for a toy vocabulary.

    Raises:
        FileNotFoundError: If *csv_file* does not exist.
        ValueError: If the file lacks the required columns, holds an unknown
            label, is empty, or if *max_length* is not a positive integer or
            *pad_token_id* is negative.
    """

    def __init__(
        self,
        csv_file: Path,
        tokenizer,
        max_length: int | None = None,
        pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
    ) -> None:
        path = Path(csv_file)
        if not path.is_file():
            raise FileNotFoundError(f"classification CSV not found: {path}")
        if max_length is not None and (
            isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1
        ):
            raise ValueError(f"max_length must be a positive integer or None, got {max_length!r}")
        if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int) or pad_token_id < 0:
            raise ValueError(f"pad_token_id must be a non-negative integer, got {pad_token_id!r}")

        frame = pd.read_csv(path)
        missing = [column for column in _REQUIRED_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(
                f"{path} is missing required columns {missing}; "
                "expected a 'label' column and a 'text' column"
            )
        if frame.empty:
            raise ValueError(f"{path} contains no rows to encode")
        unknown = sorted(set(frame["label"]) - set(LABEL_TO_ID))
        if unknown:
            raise ValueError(
                f"{path} holds unknown labels {unknown}; "
                f"expected only {sorted(LABEL_TO_ID)}"
            )

        # Encode everything once; every later access is a list index.
        encoded_texts = [list(tokenizer.encode(str(text))) for text in frame["text"]]
        self.max_length = (
            int(max_length) if max_length is not None else max(len(ids) for ids in encoded_texts)
        )
        # Truncate first, then pad: doing it in the other order would drop the
        # padding and leave ragged rows.
        encoded_texts = [ids[: self.max_length] for ids in encoded_texts]
        self.encoded_texts: list[list[int]] = [
            ids + [pad_token_id] * (self.max_length - len(ids)) for ids in encoded_texts
        ]
        self.labels: list[int] = [LABEL_TO_ID[label] for label in frame["label"]]
        self.path = path
        self.pad_token_id = int(pad_token_id)

    def __len__(self) -> int:
        """Number of messages in the CSV."""
        return len(self.encoded_texts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(ids int64 [T], label int64 scalar)`` for row *idx*."""
        ids = torch.tensor(self.encoded_texts[idx], dtype=torch.long)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return ids, label


def replace_output_head(model: GPTModel, num_classes: int = 2) -> GPTModel:
    """Freeze *model*'s backbone and attach a fresh classifier head.

    The hidden width is read from the existing head rather than passed in, so the
    same call works for every model size: it maps "whatever the final layer norm
    produces" to ``num_classes`` logits.  The new layer is ordinary
    ``nn.Linear(emb_dim, num_classes)`` with a bias, and it is created *after* the
    freeze loop, which is what leaves it trainable.

    Args:
        model: A :class:`~from_scratch_lib.book1.gpt.GPTModel` (or anything with a
            linear ``out_head`` attribute and a ``parameters()`` method).
        num_classes: Number of output logits; must be at least ``2``.  A binary
            task still uses two logits so the loss stays cross-entropy over
            classes instead of a specialised single-logit formulation.

    Returns:
        The same model object, mutated in place: every pre-existing parameter is
        frozen and ``out_head`` is a new trainable linear layer.

    Raises:
        ValueError: If *num_classes* is not an integer of at least ``2``, or the
            model has no ``nn.Linear`` named ``out_head``.
    """
    if isinstance(num_classes, bool) or not isinstance(num_classes, int):
        raise ValueError(f"num_classes must be an integer, got {num_classes!r}")
    if num_classes < 2:
        raise ValueError(f"num_classes must be at least 2, got {num_classes}")
    head = getattr(model, "out_head", None)
    if not isinstance(head, nn.Linear):
        raise ValueError(
            "model must expose a torch.nn.Linear attribute named 'out_head', "
            f"got {type(head).__name__}"
        )
    emb_dim = head.in_features

    # Freeze the pretrained part first; the new head is built afterwards so its
    # own parameters keep requires_grad=True.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.out_head = nn.Linear(emb_dim, num_classes)
    return model
