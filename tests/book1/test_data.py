"""CPU smoke tests for :mod:`from_scratch_lib.book1.data`.

The tests import the module directly (never the notebook) and pin down what the
M7 training lessons depend on: the complete-window count, ``int64`` tensors of
shape ``(max_length,)``, targets shifted by one position, the window at each end
of the stream, validation of the two window sizes, and the batching behaviour of
the packaged factory.

Everything runs offline on CPU in well under a second.  :func:`create_dataloader_v1`
would otherwise build GPT-2's byte-pair encoding, whose merge table is downloaded
on first use, so the tests replace the module's ``get_gpt2_encoding`` with a
deterministic word-level tokenizer and assert that the factory asks for the GPT-2
encoding exactly once.
"""

from __future__ import annotations

import inspect
import math

import pytest
import torch
from torch.utils.data import DataLoader

from from_scratch_lib.book1 import data as data_module
from from_scratch_lib.book1.data import GPTDatasetV1, Tokenizer, create_dataloader_v1
from from_scratch_lib.book1.tokenizer import SimpleTokenizerV2, build_vocab

TEXT = "the lamp was cold and the sea did not care"
WORD_TOKENIZER = SimpleTokenizerV2(build_vocab(TEXT))
WORD_TOKENS = WORD_TOKENIZER.encode(TEXT)


class ListTokenizer:
    """Tokenizer stand-in that always returns the ids it was built with."""

    def __init__(self, ids: list[int]) -> None:
        self.ids = list(ids)
        self.calls = 0

    def encode(self, text: str) -> list[int]:
        self.calls += 1
        return list(self.ids)


def _ids(count: int) -> list[int]:
    """Return ``count`` distinct 1-based ids (id 0 stays unused, as in real text)."""
    return list(range(1, count + 1))


def _complete_windows(n_tokens: int, max_length: int, stride: int) -> int:
    """Number of windows that own a full target: ceil((n - max_length) / stride)."""
    return max(0, math.ceil((n_tokens - max_length) / stride))


@pytest.mark.parametrize(
    ("n_tokens", "max_length", "stride", "expected"),
    [
        (250, 4, 4, 62),
        (250, 4, 1, 246),
        (250, 4, 5, 50),
        (250, 4, 2, 123),
        (8, 4, 4, 1),
        (4, 4, 4, 0),  # the last window would have no target at all
        (3, 4, 4, 0),  # text shorter than the window
        (0, 4, 4, 0),  # empty text
    ],
)
def test_window_count_counts_only_complete_windows(
    n_tokens: int, max_length: int, stride: int, expected: int
) -> None:
    dataset = GPTDatasetV1("", ListTokenizer(_ids(n_tokens)), max_length, stride)
    assert len(dataset) == expected
    assert len(dataset) == _complete_windows(n_tokens, max_length, stride)
    # The closed form in INTERFACES.md keeps the same count unless n - max_length
    # is an exact multiple of stride, where it asks for one extra, short window.
    if n_tokens >= max_length:
        naive = max(0, (n_tokens - max_length) // stride + 1)
        assert len(dataset) == (
            naive - 1 if (n_tokens - max_length) % stride == 0 else naive
        )


def test_every_window_has_a_full_target() -> None:
    # 8 ids, window 4, stride 4: the start at position 4 has only 3 target ids
    # left (ids 5, 6, 7), so only the window at position 0 is complete.
    dataset = GPTDatasetV1("", ListTokenizer(_ids(8)), max_length=4, stride=4)
    assert len(dataset) == 1
    assert max(0, (8 - 4) // 4 + 1) == 2  # the INTERFACES.md form over-counts here
    for inputs, targets in dataset:
        assert inputs.shape == (4,)
        assert targets.shape == (4,)


def test_samples_are_int64_tensors_of_max_length() -> None:
    dataset = GPTDatasetV1(TEXT, WORD_TOKENIZER, max_length=4, stride=2)
    assert len(dataset) == _complete_windows(len(WORD_TOKENS), 4, 2)
    for index, (inputs, targets) in enumerate(dataset):
        assert isinstance(inputs, torch.Tensor)
        assert isinstance(targets, torch.Tensor)
        assert inputs.shape == (4,)
        assert targets.shape == (4,)
        assert inputs.dtype is torch.int64
        assert targets.dtype is torch.int64
        start = index * 2
        assert inputs.tolist() == WORD_TOKENS[start : start + 4]
        assert targets.tolist() == WORD_TOKENS[start + 1 : start + 5]


def test_targets_are_the_inputs_shifted_by_one() -> None:
    dataset = GPTDatasetV1(TEXT, WORD_TOKENIZER, max_length=3, stride=1)
    for index, (inputs, targets) in enumerate(dataset):
        assert torch.equal(targets[:-1], inputs[1:])
        assert int(targets[-1]) == WORD_TOKENS[index + 3]


def test_last_window_ends_on_the_final_token_for_stride_one() -> None:
    n_tokens = len(WORD_TOKENS)
    dataset = GPTDatasetV1(TEXT, WORD_TOKENIZER, max_length=4, stride=1)
    assert len(dataset) == n_tokens - 4
    last_inputs, last_targets = dataset[len(dataset) - 1]
    assert last_inputs.tolist() == WORD_TOKENS[n_tokens - 5 : n_tokens - 1]
    assert last_targets.tolist() == WORD_TOKENS[n_tokens - 4 :]
    assert int(last_targets[-1]) == WORD_TOKENS[-1]


def test_last_window_stops_where_the_next_stride_would_run_short() -> None:
    n_tokens = len(WORD_TOKENS)
    dataset = GPTDatasetV1(TEXT, WORD_TOKENIZER, max_length=4, stride=4)
    starts = list(range(0, n_tokens - 4, 4))
    assert len(dataset) == len(starts)
    for index, start in enumerate(starts):
        inputs, targets = dataset[index]
        assert inputs.tolist() == WORD_TOKENS[start : start + 4]
        assert targets.tolist() == WORD_TOKENS[start + 1 : start + 5]


def test_stride_one_shifts_the_window_by_one_token() -> None:
    dataset = GPTDatasetV1(TEXT, WORD_TOKENIZER, max_length=4, stride=1)
    for index in range(len(dataset) - 1):
        first_inputs, _ = dataset[index]
        second_inputs, _ = dataset[index + 1]
        assert second_inputs.tolist() == first_inputs.tolist()[1:] + [
            WORD_TOKENS[index + 4]
        ]


def test_disjoint_windows_when_stride_equals_max_length() -> None:
    dataset = GPTDatasetV1(TEXT, WORD_TOKENIZER, max_length=4, stride=4)
    assert len(dataset) == 2
    first_inputs, _ = dataset[0]
    second_inputs, _ = dataset[1]
    assert first_inputs.tolist() == WORD_TOKENS[0:4]
    assert second_inputs.tolist() == WORD_TOKENS[4:8]


def test_empty_and_short_text_have_no_windows() -> None:
    assert len(GPTDatasetV1("", WORD_TOKENIZER, 4, 4)) == 0
    short = SimpleTokenizerV2(build_vocab("tea pot"))
    assert len(GPTDatasetV1("tea pot", short, 4, 4)) == 0


@pytest.mark.parametrize(
    ("max_length", "stride", "message"),
    [
        (0, 1, "max_length"),
        (-3, 1, "max_length"),
        (4, 0, "stride"),
        (4, -2, "stride"),
    ],
)
def test_window_size_validation(max_length: int, stride: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        GPTDatasetV1("text", WORD_TOKENIZER, max_length, stride)


def test_tokenizer_without_encode_is_rejected() -> None:
    with pytest.raises(TypeError, match="encode"):
        GPTDatasetV1("text", object(), 4, 4)


def test_word_tokenizer_satisfies_the_protocol() -> None:
    assert isinstance(WORD_TOKENIZER, Tokenizer)
    assert not isinstance(object(), Tokenizer)


def test_dataset_is_deterministic() -> None:
    first = GPTDatasetV1(TEXT, WORD_TOKENIZER, 4, 2)
    second = GPTDatasetV1(TEXT, WORD_TOKENIZER, 4, 2)
    assert len(first) == len(second)
    for index in range(len(first)):
        assert torch.equal(first[index][0], second[index][0])
        assert torch.equal(first[index][1], second[index][1])


def test_factory_signature_matches_the_interface() -> None:
    signature = inspect.signature(create_dataloader_v1)
    parameters = list(signature.parameters.values())
    assert parameters[0].name == "txt"
    assert parameters[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert [parameter.name for parameter in parameters[1:]] == [
        "batch_size",
        "max_length",
        "stride",
        "shuffle",
        "drop_last",
        "num_workers",
    ]
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for parameter in parameters[1:]
    )
    assert {parameter.name: parameter.default for parameter in parameters[1:]} == {
        "batch_size": 4,
        "max_length": 256,
        "stride": 128,
        "shuffle": True,
        "drop_last": True,
        "num_workers": 0,
    }
    assert str(signature.return_annotation) == "DataLoader"


def _patch_tokenizer(monkeypatch: pytest.MonkeyPatch, tokenizer: ListTokenizer) -> None:
    """Replace the module's GPT-2 lookup with an offline tokenizer."""
    monkeypatch.setattr(data_module, "get_gpt2_encoding", lambda: tokenizer)


def test_factory_asks_for_the_gpt2_encoding_once(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer = ListTokenizer(_ids(20))
    _patch_tokenizer(monkeypatch, tokenizer)
    loader = create_dataloader_v1(
        "ignored", batch_size=2, max_length=4, stride=4, shuffle=False
    )
    assert isinstance(loader, DataLoader)
    assert tokenizer.calls == 1
    assert len(loader.dataset) == 4


def test_factory_batches_match_a_hand_built_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = ListTokenizer(_ids(20))
    _patch_tokenizer(monkeypatch, tokenizer)
    loader = create_dataloader_v1(
        "ignored", batch_size=2, max_length=4, stride=4, shuffle=False
    )
    reference = DataLoader(
        GPTDatasetV1("ignored", tokenizer, max_length=4, stride=4),
        batch_size=2,
        shuffle=False,
        drop_last=True,
    )
    assert len(loader) == len(reference) == 2
    for produced, expected in zip(loader, reference, strict=True):
        assert isinstance(produced, list)
        assert len(produced) == 2
        assert torch.equal(produced[0], expected[0])
        assert torch.equal(produced[1], expected[1])
        assert produced[0].shape == (2, 4)


def test_factory_drop_last_controls_the_short_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = ListTokenizer(_ids(20))
    _patch_tokenizer(monkeypatch, tokenizer)
    common = {"batch_size": 2, "max_length": 2, "stride": 2, "shuffle": False}
    kept = create_dataloader_v1("ignored", drop_last=True, **common)
    kept_everything = create_dataloader_v1("ignored", drop_last=False, **common)
    assert len(kept.dataset) == 9
    assert len(kept) == 4
    assert len(kept_everything) == 5
    assert [tuple(batch[0].shape) for batch in kept_everything] == [
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (1, 2),
    ]


def test_factory_is_deterministic_without_shuffle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = ListTokenizer(_ids(12))
    _patch_tokenizer(monkeypatch, tokenizer)
    first = create_dataloader_v1(
        "ignored", batch_size=3, max_length=3, stride=3, shuffle=False
    )
    second = create_dataloader_v1(
        "ignored", batch_size=3, max_length=3, stride=3, shuffle=False
    )
    for produced, expected in zip(first, second, strict=True):
        assert torch.equal(produced[0], expected[0])
        assert torch.equal(produced[1], expected[1])


def test_factory_keeps_every_window_when_shuffling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = ListTokenizer(_ids(12))
    _patch_tokenizer(monkeypatch, tokenizer)
    dataset = GPTDatasetV1("ignored", tokenizer, max_length=2, stride=2)
    shuffled = create_dataloader_v1(
        "ignored", batch_size=2, max_length=2, stride=2, shuffle=True, drop_last=False
    )
    assert len(dataset) == 5
    assert len(shuffled) == 3
    produced = [row.tolist() for batch in shuffled for row in batch[0]]
    expected = [dataset[index][0].tolist() for index in range(len(dataset))]
    assert sorted(produced) == sorted(expected)
