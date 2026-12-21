"""Next-token datasets and data loaders for the M7 LLM pipeline.

A language model is trained on one long stream of token ids and a single task:
predict the next id.  This module turns that stream into the two tensors a
training loop needs.

* :class:`GPTDatasetV1` slides a window of ``max_length`` ids across the stream.
  Each window becomes one example: ``input_ids`` holds the window and
  ``target_ids`` holds the same window shifted right by one position, so
  ``target_ids[t]`` is the token that follows ``input_ids[t]``.
* :func:`create_dataloader_v1` wraps the dataset in a
  :class:`torch.utils.data.DataLoader` that groups windows into batches; it
  builds the tokenizer it needs (GPT-2's byte-pair encoding) itself.

Window count
------------
For a stream of ``n_tokens`` ids, a window length ``max_length`` and a stride,
the dataset holds ``max(0, ceil((n_tokens - max_length) / stride))`` complete
windows, which is the same as ``max(0, (n_tokens - max_length - 1) // stride + 1)``.
Every window must own a full set of ``max_length`` *targets*, and the last target
of a window sits one id past its last input.  A window that starts at position
``n_tokens - max_length`` therefore has only ``max_length - 1`` target ids left,
so the final usable start is ``n_tokens - max_length - 1``.  ``INTERFACES.md``
states the same count as ``(n_tokens - max_length) // stride + 1``; the two
expressions agree whenever ``n_tokens - max_length`` is not an exact multiple of
``stride``, and in the multiple case the ``+1`` form asks for one window that
cannot supply a full target.  Complete windows win here, because a short target
cannot be stacked into a batch.

Both tensors of an example are ``int64`` with shape ``(max_length,)``.  The
smaller the ``stride``, the more the windows overlap: ``stride=1`` shifts the
window by one id, ``stride=max_length`` makes the windows disjoint.

Everything here is pure Python plus PyTorch indexing, so constructing a dataset
is cheap.  The one callable that can touch the network is
:func:`create_dataloader_v1`, and only through
:func:`from_scratch_lib.book1.tokenizer.get_gpt2_encoding`, which downloads
GPT-2's merge table once and then reads it from a local cache.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
from torch.utils.data import DataLoader, Dataset

from from_scratch_lib.book1.tokenizer import get_gpt2_encoding

__all__ = ["GPTDatasetV1", "Tokenizer", "create_dataloader_v1"]


@runtime_checkable
class Tokenizer(Protocol):
    """The only ability this module needs: text in, token ids out.

    A tokenizer for these lessons is any object with an ``encode`` method that
    accepts a string and returns a sequence of integers.  That keeps the dataset
    independent of *which* tokenizer produced the ids -- the word-level one built
    in M7.1 and GPT-2's byte-pair encoding are interchangeable here.
    """

    def encode(self, text: str) -> list[int]:
        """Return the token ids of ``text``."""
        ...


class GPTDatasetV1(Dataset):
    """A sliding-window next-token dataset over one long string of text.

    The text is encoded once, into one flat list of token ids.  Every window has
    exactly ``max_length`` input ids and exactly ``max_length`` target ids.
    Windows start at positions ``0, stride, 2*stride, ...`` and stop while a full
    target is still available, so no window is ever padded and no target ever
    points past the end of the stream.

    Args:
        txt: The raw text; it is encoded inside the constructor.
        tokenizer: Any object with ``encode(text) -> list[int]``.
        max_length: Number of token ids per window (the *context length*).
        stride: Distance between the starts of consecutive windows.

    Raises:
        ValueError: If ``max_length`` or ``stride`` is smaller than ``1``.
        TypeError: If ``tokenizer`` has no callable ``encode`` method.

    Examples:
        >>> from from_scratch_lib.book1.tokenizer import SimpleTokenizerV2, build_vocab
        >>> text = "a b c d e"
        >>> tokenizer = SimpleTokenizerV2(build_vocab(text))
        >>> dataset = GPTDatasetV1(text, tokenizer, max_length=2, stride=2)
        >>> len(dataset)
        2
    """

    def __init__(
        self, txt: str, tokenizer: Tokenizer, max_length: int, stride: int
    ) -> None:
        if max_length < 1:
            raise ValueError(f"max_length must be at least 1, got {max_length}")
        if stride < 1:
            raise ValueError(f"stride must be at least 1, got {stride}")
        if not callable(getattr(tokenizer, "encode", None)):
            raise TypeError("tokenizer must provide a callable encode(text) method")

        self.max_length = max_length
        self.stride = stride
        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []

        token_ids = tokenizer.encode(txt)
        # A window starting at `start` reads inputs [start, start+max_length) and
        # targets [start+1, start+max_length+1), so the stop value is
        # len(token_ids) - max_length: the last start that still has a full
        # target.  Starting at len(token_ids) - max_length would leave the final
        # target one id short.
        for start in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[start : start + max_length]))
            self.target_ids.append(
                torch.tensor(token_ids[start + 1 : start + max_length + 1])
            )

    def __len__(self) -> int:
        """Number of complete windows in the dataset."""
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one ``(input_ids, target_ids)`` pair of ``int64`` tensors."""
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(
    txt: str,
    *,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Bundle a :class:`GPTDatasetV1` into a batching :class:`DataLoader`.

    This is the packaged form of the two steps a training script repeats: encode
    the text into windows, then group the windows into batches of ids.  The
    tokenizer is GPT-2's byte-pair encoding, taken from
    :func:`from_scratch_lib.book1.tokenizer.get_gpt2_encoding`; that call is the
    only place this function can reach the network (the first time it runs on a
    machine), and the notebook's fast path therefore builds the same loader from
    an offline tokenizer instead.

    Args:
        txt: The raw training text.
        batch_size: Number of windows per batch.
        max_length: Number of token ids per window.
        stride: Distance between consecutive window starts.
        shuffle: Whether each epoch visits the windows in a new order.
        drop_last: Drop a final batch shorter than ``batch_size``, which avoids
            a loss spike from a tiny batch.
        num_workers: Number of worker processes that build batches.

    Returns:
        A :class:`torch.utils.data.DataLoader` whose batches are lists of two
        ``int64`` tensors of shape ``(batch_size, max_length)``.  The default
        collate function returns a *list* (the dataset returns a tuple), so
        ``inputs, targets = next(iter(loader))`` is the idiomatic unpacking.

    Examples:
        >>> loader = create_dataloader_v1("one two three", batch_size=2, max_length=2)
        >>> inputs, targets = next(iter(loader))  # doctest: +SKIP
    """
    tokenizer = get_gpt2_encoding()
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
