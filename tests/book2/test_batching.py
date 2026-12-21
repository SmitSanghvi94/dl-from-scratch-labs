"""CPU smoke test for ``from_scratch_lib.book2.batching`` (M10.2).

The two functions under test are model- and tokenizer-agnostic, so the fixtures
here are deliberately small: a character-level tokenizer with the
``tokenizers.Tokenizer`` surface and a stub next-token model whose argmax is
``(last token + 1) % vocab_size``.  That model makes every generated id
predictable by hand, which is what lets the expected strings below be written as
literals instead of computed from the implementation.
"""

from __future__ import annotations

import pytest
import torch

from from_scratch_lib.book2.batching import batched_generate, left_pad_batch


class _Encoding:
    """The ``.ids`` object a ``tokenizers.Tokenizer.encode`` call returns."""

    def __init__(self, ids: list[int]) -> None:
        self.ids = list(ids)


class StubTokenizer:
    """Character-level tokenizer with the surface ``batched_generate`` uses.

    ``<|endoftext|>`` is id 0 unless ``with_eos`` is false; characters of ``vocab``
    are ids 1, 2, ....  ``pad_token_id`` can be attached as an attribute to test
    which pad id the generator prefers.
    """

    def __init__(
        self,
        vocab: str = "abcd",
        *,
        with_eos: bool = True,
        pad_attribute: int | None = None,
    ) -> None:
        table = {character: index + 1 for index, character in enumerate(vocab)}
        if with_eos:
            table["<|endoftext|>"] = 0
        self._table = table
        self._inverse = {index: token for token, index in table.items()}
        if pad_attribute is not None:
            self.pad_token_id = pad_attribute

    def token_to_id(self, token: str) -> int | None:
        return self._table.get(token)

    def encode(self, text: str) -> _Encoding:
        return _Encoding([self._table[character] for character in text])

    def decode(self, ids: list[int]) -> str:
        return "".join(self._inverse.get(int(token), "?") for token in ids)


class NextTokenModel(torch.nn.Module):
    """Logits peak on ``(last token + 1) % vocab_size``; records what it receives."""

    def __init__(self, vocab_size: int = 5) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.masks: list[torch.Tensor | None] = []
        self.inputs: list[torch.Tensor] = []
        self.grad_flags: list[bool] = []

    def forward(
        self,
        in_idx: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.inputs.append(in_idx.clone())
        self.masks.append(None if attention_mask is None else attention_mask.clone())
        self.grad_flags.append(torch.is_grad_enabled())
        logits = torch.full((*in_idx.shape, self.vocab_size), -10.0)
        target = (in_idx[:, -1] + 1) % self.vocab_size
        logits.scatter_(-1, target.unsqueeze(-1).unsqueeze(-1).expand(*in_idx.shape, 1), 10.0)
        return logits


def _fresh() -> tuple[StubTokenizer, NextTokenModel]:
    return StubTokenizer("abcd"), NextTokenModel(vocab_size=5)


# ---------------------------------------------------------------------------
# left_pad_batch
# ---------------------------------------------------------------------------


def test_left_pad_batch_right_aligns_rows() -> None:
    ids, mask = left_pad_batch([[5, 6], [7, 8, 9]], pad_token_id=0)

    assert ids.tolist() == [[0, 5, 6], [7, 8, 9]]
    assert mask.tolist() == [[False, True, True], [True, True, True]]
    assert tuple(ids.shape) == (2, 3)
    assert tuple(mask.shape) == (2, 3)
    assert ids.dtype == torch.int64
    assert mask.dtype == torch.bool
    assert ids.device.type == "cpu" and mask.device.type == "cpu"


def test_left_pad_batch_preserves_token_order() -> None:
    sequences = [[4, 1, 2], [3], [9, 8, 7, 6]]
    ids, mask = left_pad_batch(sequences, pad_token_id=0)

    for row, sequence in enumerate(sequences):
        kept = ids[row][mask[row]].tolist()
        assert kept == sequence
    # The mask is derived from the row lengths, so it never depends on the ids.
    assert mask.sum(dim=-1).tolist() == [len(sequence) for sequence in sequences]


def test_left_pad_batch_uses_the_requested_pad_id() -> None:
    ids, mask = left_pad_batch([[1, 2], [3]], pad_token_id=42)

    assert ids.tolist() == [[1, 2], [42, 3]]
    assert mask.tolist() == [[True, True], [False, True]]


def test_left_pad_batch_single_row_has_no_padding() -> None:
    ids, mask = left_pad_batch([[9, 8, 7]], pad_token_id=0)

    assert bool(mask.all())
    assert ids.tolist() == [[9, 8, 7]]


def test_left_pad_batch_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        left_pad_batch([], pad_token_id=0)
    with pytest.raises(ValueError, match="row 1 is empty"):
        left_pad_batch([[1], []], pad_token_id=0)
    with pytest.raises(ValueError, match="pad_token_id"):
        left_pad_batch([[1]], pad_token_id="not-an-id")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="row 0"):
        left_pad_batch([["a"]], pad_token_id=0)  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# batched_generate
# ---------------------------------------------------------------------------


def test_batched_generate_returns_one_string_per_prompt() -> None:
    tokenizer, model = _fresh()
    prompts = ["a", "ab", "abc", "abcd"]
    answers = batched_generate(model, tokenizer, prompts, batch_size=4, max_new_tokens=3)

    assert isinstance(answers, list)
    assert len(answers) == len(prompts)
    assert all(isinstance(answer, str) for answer in answers)


def test_batched_generate_greedy_answers_are_hand_checkable() -> None:
    tokenizer, model = _fresh()
    # a=1 -> b(2), c(3), d(4); ab=1,2 -> c(3), d(4), eos(0) stops.
    answers = batched_generate(model, tokenizer, ["a", "ab"], batch_size=2, max_new_tokens=5)

    assert answers == ["bcd", "cd"]
    assert all("<|endoftext|>" not in answer for answer in answers)


def test_batched_generate_chunk_size_does_not_change_greedy_answers() -> None:
    tokenizer, model = _fresh()
    prompts = ["a", "ab", "abc", "abcd", "b", "bc"]
    reference = batched_generate(model, tokenizer, prompts, batch_size=1, max_new_tokens=4)

    for batch_size in (2, 3, 4, 6, 16):
        assert batched_generate(model, tokenizer, prompts, batch_size=batch_size, max_new_tokens=4) == reference
    assert len(reference) == len(prompts)


def test_batched_generate_passes_a_growing_boolean_mask() -> None:
    tokenizer, model = _fresh()
    # "a" pads to width 3, "abc" needs no padding.
    batched_generate(model, tokenizer, ["a", "abc"], batch_size=2, max_new_tokens=2)

    assert len(model.masks) == 2
    first = model.masks[0]
    assert first is not None
    assert first.dtype == torch.bool
    assert first.tolist() == [[False, False, True], [True, True, True]]
    # Every decoding step appends one real column to the mask and to the ids.
    assert [mask.shape[1] for mask in model.masks] == [3, 4]
    assert [ids.shape[1] for ids in model.inputs] == [3, 4]
    assert all(mask is not None and mask[:, -1].all() for mask in model.masks)


def test_batched_generate_pins_finished_rows_to_the_pad_id() -> None:
    tokenizer, model = _fresh()
    # "d" reaches eos(0) after one step, "a" needs four, so within three steps the
    # batch contains one finished row that must be pinned and one live row.
    answers = batched_generate(model, tokenizer, ["a", "d"], batch_size=2, max_new_tokens=3)

    assert answers == ["bcd", ""]
    last_inputs = model.inputs[-1]
    assert last_inputs[1, -1].item() == 0  # finished row filled with the pad id
    assert last_inputs[0, -1].item() != 0  # live row still holds its newest token


def test_batched_generate_prefers_the_tokenizer_pad_attribute() -> None:
    tokenizer = StubTokenizer("abcd", pad_attribute=7)
    model = NextTokenModel(vocab_size=5)
    batched_generate(model, tokenizer, ["a", "abc"], batch_size=2, max_new_tokens=1)

    first_input = model.inputs[0]
    assert first_input[0, 0].item() == 7  # the short row's two pads carry id 7


def test_batched_generate_falls_back_when_end_of_text_is_unknown() -> None:
    tokenizer = StubTokenizer("abcd", with_eos=False)
    model = NextTokenModel(vocab_size=5)
    # No eos id exists, so nothing stops early and every row gets two tokens.
    answers = batched_generate(model, tokenizer, ["a", "ab"], batch_size=2, max_new_tokens=2)

    assert answers == ["bc", "cd"]
    assert model.masks[0] is not None


def test_batched_generate_rows_are_independent_of_their_neighbours() -> None:
    tokenizer, model = _fresh()
    answers = batched_generate(model, tokenizer, ["a", "abc", "a", "ab"], batch_size=4, max_new_tokens=3)

    assert answers[0] == answers[2]
    assert answers[1] != answers[0]


def test_batched_generate_empty_prompt_list_returns_empty_list() -> None:
    tokenizer, model = _fresh()
    assert batched_generate(model, tokenizer, [], batch_size=4, max_new_tokens=3) == []


def test_batched_generate_greedy_is_deterministic() -> None:
    tokenizer, model = _fresh()
    first = batched_generate(model, tokenizer, ["a", "ab"], batch_size=2, max_new_tokens=3)
    second = batched_generate(model, tokenizer, ["a", "ab"], batch_size=2, max_new_tokens=3)
    assert first == second


def test_batched_generate_sampling_is_reproducible_under_a_seed() -> None:
    tokenizer, model = _fresh()
    torch.manual_seed(123)
    first = batched_generate(model, tokenizer, ["a", "b"], batch_size=2, temperature=0.9, max_new_tokens=4)
    torch.manual_seed(123)
    second = batched_generate(model, tokenizer, ["a", "b"], batch_size=2, temperature=0.9, max_new_tokens=4)
    assert first == second
    assert len(first) == 2


def test_batched_generate_rejects_bad_arguments() -> None:
    tokenizer, model = _fresh()
    with pytest.raises(ValueError, match="batch_size"):
        batched_generate(model, tokenizer, ["a"], batch_size=0)
    with pytest.raises(ValueError, match="max_new_tokens"):
        batched_generate(model, tokenizer, ["a"], max_new_tokens=0)
    with pytest.raises(ValueError, match="prompts must be a list"):
        batched_generate(model, tokenizer, "a")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="temperature"):
        batched_generate(model, tokenizer, ["a"], temperature="hot")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_p"):
        batched_generate(model, tokenizer, ["a"], temperature=0.9, top_p=0.0)


def test_batched_generate_does_not_track_gradients() -> None:
    tokenizer, model = _fresh()
    answers = batched_generate(model, tokenizer, ["a"], batch_size=1, max_new_tokens=2)

    assert answers == ["bc"]
    assert model.grad_flags and not any(model.grad_flags)
