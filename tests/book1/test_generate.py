"""CPU smoke tests for :mod:`from_scratch_lib.book1.generate`.

These tests import the module itself (never the notebook) and pin down the contract
``INTERFACES.md`` promises: a generation loop that is greedy by default, samples
when a temperature is given, filters candidates with top-k, pads finished rows with
an end-of-sequence id, and always returns ``(B, T + max_new_tokens)`` ``int64`` ids.

The model under test is a real tiny :class:`GPTModel` wherever the shape of the
generated token matters, and a scripted stub wherever the test wants to dictate the
next-token distribution exactly.  Everything runs offline on CPU in under a second.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from from_scratch_lib.book1.generate import generate
from from_scratch_lib.book1.gpt import GPTModel, generate_text_simple

VOCAB = 11
CONTEXT = 8
EMB_DIM = 8
HEADS = 2
LAYERS = 1
EOS = 5


def build_config(**overrides: Any) -> dict[str, Any]:
    """Return a tiny GPT configuration with ``overrides`` applied."""
    config: dict[str, Any] = {
        "vocab_size": VOCAB,
        "context_length": CONTEXT,
        "emb_dim": EMB_DIM,
        "n_heads": HEADS,
        "n_layers": LAYERS,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }
    config.update(overrides)
    return config


def build_model(**overrides: Any) -> GPTModel:
    """Return a tiny GPT model with ``overrides`` applied, in evaluation mode."""
    model = GPTModel(build_config(**overrides))
    model.eval()
    return model


def prompt(rows: int = 1, length: int = 3) -> torch.Tensor:
    """A deterministic batch of token ids inside the vocabulary."""
    generator = torch.Generator().manual_seed(11)
    return torch.randint(0, VOCAB, (rows, length), dtype=torch.int64, generator=generator)


def rows_for(*choices: int, height: float = 10.0) -> torch.Tensor:
    """A ``(len(choices), V)`` logit matrix whose argmax row ``i`` is ``choices[i]``."""
    matrix = torch.zeros(len(choices), VOCAB)
    for row, choice in enumerate(choices):
        matrix[row, choice] = height
    return matrix


class ConstantLogitsModel(torch.nn.Module):
    """Return one fixed ``(V,)`` logit row at every position of every row.

    A constant distribution makes the *choice* of decoding strategy the only thing
    that varies between tests, so an assertion about which ids can appear is exact.
    """

    def __init__(self, row: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("row", row.float())

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        rows, positions = in_idx.shape
        return self.row.view(1, 1, -1).expand(rows, positions, -1).clone()


class ScriptedModel(torch.nn.Module):
    """Return the next scripted ``(B, V)`` row for each forward call in turn.

    Each call consumes the next row and the last row repeats forever, so a test can
    say "this row wants the eos id on the second step and keeps wanting it" and
    check exactly what the loop does with the *other* rows of the batch.
    """

    def __init__(self, rows: list[torch.Tensor]) -> None:
        super().__init__()
        self.rows = [row.float() for row in rows]
        self.calls = 0
        self.context_length = CONTEXT

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        rows, positions = in_idx.shape
        row = self.rows[min(self.calls, len(self.rows) - 1)]
        self.calls += 1
        return row.view(rows, 1, -1).expand(rows, positions, -1).clone()


def dominant_row(index: int, height: float = 30.0) -> torch.Tensor:
    """A logit row whose argmax is ``index`` by a wide margin."""
    row = torch.zeros(VOCAB)
    row[index] = height
    return row


# ---------------------------------------------------------------------------
# Shapes, dtype, and the unchanged prefix
# ---------------------------------------------------------------------------
def test_generation_appends_exactly_max_new_tokens() -> None:
    model = build_model()
    start = prompt(rows=2, length=3)
    out = generate(model, start, max_new_tokens=4, context_size=CONTEXT)
    assert out.shape == (2, 7)
    assert out.dtype == torch.int64
    assert out.device == start.device
    assert torch.equal(out[:, :3], start)


def test_zero_new_tokens_returns_the_prompt() -> None:
    model = build_model()
    start = prompt(rows=1, length=3)
    out = generate(model, start, max_new_tokens=0, context_size=CONTEXT)
    assert torch.equal(out, start)
    assert out.dtype == torch.int64


def test_generated_ids_stay_inside_the_vocabulary() -> None:
    model = build_model()
    out = generate(model, prompt(), max_new_tokens=6, context_size=CONTEXT, temperature=0.5)
    assert bool(out.min() >= 0) and bool(out.max() < VOCAB)


def test_an_int32_prompt_comes_back_as_int64() -> None:
    model = build_model()
    start = prompt(rows=1, length=3).to(torch.int32)
    out = generate(model, start, max_new_tokens=2, context_size=CONTEXT)
    assert out.dtype == torch.int64
    assert torch.equal(out[:, :3], start.to(torch.int64))


def test_the_prompt_tensor_is_not_modified() -> None:
    model = build_model()
    start = prompt(rows=1, length=3)
    original = start.clone()
    generate(model, start, max_new_tokens=3, context_size=CONTEXT, temperature=0.7)
    assert torch.equal(start, original)


def test_generation_leaves_no_gradient_on_the_parameters() -> None:
    model = build_model()
    generate(model, prompt(), max_new_tokens=3, context_size=CONTEXT, temperature=0.8, top_k=4)
    assert all(parameter.grad is None for parameter in model.parameters())


# ---------------------------------------------------------------------------
# Greedy is the default and matches the simpler loop it generalises
# ---------------------------------------------------------------------------
def test_the_default_temperature_is_greedy() -> None:
    model = build_model()
    start = prompt(rows=2, length=4)
    out = generate(model, start, max_new_tokens=5, context_size=CONTEXT)
    assert torch.equal(out, generate_text_simple(model, start, 5, CONTEXT))


def test_greedy_generation_is_repeatable() -> None:
    model = build_model()
    start = prompt(rows=1, length=3)
    first = generate(model, start, max_new_tokens=6, context_size=CONTEXT)
    second = generate(model, start, max_new_tokens=6, context_size=CONTEXT)
    assert torch.equal(first, second)


def test_a_negative_temperature_is_treated_as_greedy() -> None:
    model = build_model()
    start = prompt(rows=1, length=3)
    assert torch.equal(
        generate(model, start, 4, CONTEXT, temperature=-1.5),
        generate(model, start, 4, CONTEXT, temperature=0.0),
    )


def test_top_k_cannot_change_a_greedy_result() -> None:
    model = build_model()
    start = prompt(rows=1, length=3)
    assert torch.equal(
        generate(model, start, 4, CONTEXT, temperature=0.0, top_k=1),
        generate(model, start, 4, CONTEXT, temperature=0.0),
    )


def test_greedy_picks_the_argmax_of_the_last_position() -> None:
    model = build_model()
    start = prompt(rows=1, length=5)
    out = generate(model, start, 1, context_size=3)
    with torch.no_grad():
        expected = model(start[:, -3:])[:, -1, :].argmax(dim=-1, keepdim=True)
    assert torch.equal(out[:, -1:], expected)


def test_generation_works_on_a_model_without_a_context_length_attribute() -> None:
    model = ConstantLogitsModel(dominant_row(index=2))
    out = generate(model, prompt(), 3, context_size=5, eos_id=EOS)
    assert out.shape == (1, 6)
    assert bool(out[:, 3:].eq(2).all())


# ---------------------------------------------------------------------------
# Temperature sampling
# ---------------------------------------------------------------------------
def test_sampling_is_reproducible_with_the_same_seed() -> None:
    model = build_model()
    start = prompt(rows=2, length=3)
    torch.manual_seed(123)
    first = generate(model, start, 4, CONTEXT, temperature=0.9)
    torch.manual_seed(123)
    second = generate(model, start, 4, CONTEXT, temperature=0.9)
    assert torch.equal(first, second)


def test_sampling_visits_more_than_one_continuation() -> None:
    model = build_model()
    start = prompt(rows=1, length=3)
    continuations: set[tuple[int, ...]] = set()
    for seed in range(20):
        torch.manual_seed(seed)
        out = generate(model, start, 3, CONTEXT, temperature=1.2)
        continuations.add(tuple(out[0, 3:].tolist()))
    assert len(continuations) > 1


def test_a_tiny_temperature_approaches_greedy() -> None:
    model = ConstantLogitsModel(dominant_row(index=3))
    start = prompt(rows=1, length=2)
    greedy = generate(model, start, 3, CONTEXT, temperature=0.0)
    sharp = generate(model, start, 3, CONTEXT, temperature=0.001)
    assert torch.equal(sharp, greedy)
    assert bool((greedy[:, 2:] == 3).all())


def test_sampling_respects_the_top_k_candidates() -> None:
    row = torch.tensor([0.0, 9.0, 8.0, 0.5, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0])
    model = ConstantLogitsModel(row)
    start = prompt(rows=2, length=2)
    out = generate(model, start, 8, CONTEXT, temperature=1.0, top_k=2)
    allowed = {1, 2}
    assert set(out[:, 2:].flatten().tolist()) <= allowed


def test_top_k_of_one_is_greedy_even_with_a_temperature() -> None:
    model = build_model()
    start = prompt(rows=1, length=3)
    sampled = generate(model, start, 5, CONTEXT, temperature=2.0, top_k=1)
    greedy = generate(model, start, 5, CONTEXT, temperature=0.0)
    assert torch.equal(sampled, greedy)


def test_a_top_k_wider_than_the_vocabulary_is_no_filter() -> None:
    model = build_model()
    start = prompt(rows=1, length=3)
    torch.manual_seed(7)
    unfiltered = generate(model, start, 4, CONTEXT, temperature=1.0)
    torch.manual_seed(7)
    wide = generate(model, start, 4, CONTEXT, temperature=1.0, top_k=VOCAB * 20)
    assert torch.equal(unfiltered, wide)


def test_top_k_has_no_effect_on_the_return_shape() -> None:
    model = build_model()
    out = generate(model, prompt(rows=3, length=2), 5, CONTEXT, temperature=1.0, top_k=3)
    assert out.shape == (3, 7)


# ---------------------------------------------------------------------------
# End-of-sequence handling: stop this row, keep the others running
# ---------------------------------------------------------------------------
def test_a_finished_row_is_padded_with_the_eos_id() -> None:
    model = ScriptedModel([rows_for(EOS, 2), rows_for(3, 7)])
    start = prompt(rows=2, length=3)
    out = generate(model, start, 3, CONTEXT, eos_id=EOS)
    assert out.shape == (2, 6)
    # Row 0 hit eos on the first step, so every later step repeats it.
    assert out[0, 3:].tolist() == [EOS, EOS, EOS]
    # Row 1 kept generating its own argmax choices.
    assert out[1, 3:].tolist() == [2, 7, 7]


def test_a_row_can_finish_later_than_its_batch_mate() -> None:
    model = ScriptedModel([rows_for(1, 4), rows_for(EOS, 6), rows_for(3, 6)])
    out = generate(model, prompt(rows=2, length=3), 4, CONTEXT, eos_id=EOS)
    assert out.shape == (2, 7)
    assert out[0, 3:].tolist() == [1, EOS, EOS, EOS]
    assert out[1, 3:].tolist() == [4, 6, 6, 6]


def test_an_eos_id_that_never_wins_generates_the_full_length() -> None:
    model = ConstantLogitsModel(dominant_row(index=1))
    out = generate(model, prompt(rows=2, length=2), 4, CONTEXT, eos_id=EOS)
    assert out.shape == (2, 6)
    assert not bool(out[:, 2:].eq(EOS).any())


def test_without_an_eos_id_the_full_length_is_always_returned() -> None:
    model = ScriptedModel([rows_for(EOS, EOS)])
    out = generate(model, prompt(rows=2, length=3), 3, CONTEXT)
    assert out.shape == (2, 6)


def test_eos_padding_keeps_the_row_that_never_ends_alive() -> None:
    model = ScriptedModel([rows_for(EOS, 0)])
    out = generate(model, prompt(rows=2, length=2), 6, CONTEXT, eos_id=EOS)
    assert out[0, 2:].eq(EOS).all()
    assert not out[1, 2:].eq(EOS).any()


# ---------------------------------------------------------------------------
# The model's own window is respected
# ---------------------------------------------------------------------------
def test_a_context_size_beyond_the_model_window_is_rejected() -> None:
    model = build_model()
    with pytest.raises(ValueError, match="context_size 9 exceeds the model's context_length 8"):
        generate(model, prompt(), 2, CONTEXT + 1)


def test_a_context_size_narrower_than_the_window_is_honoured() -> None:
    model = build_model()
    start = prompt(rows=1, length=6)
    out = generate(model, start, 1, context_size=2)
    with torch.no_grad():
        expected = model(start[:, -2:])[:, -1, :].argmax(dim=-1, keepdim=True)
    assert torch.equal(out[:, -1:], expected)


def test_a_prompt_longer_than_the_window_is_cropped_not_rejected() -> None:
    model = build_model()
    start = prompt(rows=1, length=CONTEXT + 2)
    out = generate(model, start, 2, CONTEXT)
    assert out.shape == (1, CONTEXT + 4)
    assert torch.equal(out[:, : CONTEXT + 2], start)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_new_tokens": -1}, "max_new_tokens must be non-negative, got -1"),
        ({"context_size": 0}, "context_size must be a positive integer, got 0"),
        ({"top_k": 0}, "top_k must be at least 1, got 0"),
        ({"eos_id": -2}, "eos_id must be non-negative, got -2"),
        ({"temperature": float("nan")}, "temperature must be a finite number"),
        ({"temperature": float("inf")}, "temperature must be a finite number"),
    ],
)
def test_bad_generation_arguments_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    model = build_model()
    call: dict[str, Any] = {"max_new_tokens": 2, "context_size": CONTEXT, **kwargs}
    with pytest.raises(ValueError, match=message):
        generate(model, prompt(), **call)


def test_a_one_dimensional_prompt_is_rejected() -> None:
    with pytest.raises(ValueError, match="idx must be a 2-D integer tensor"):
        generate(build_model(), torch.tensor([1, 2, 3]), 1, CONTEXT)


def test_a_float_prompt_is_rejected() -> None:
    with pytest.raises(ValueError, match="idx must be a 2-D integer tensor"):
        generate(build_model(), torch.tensor([[1.0, 2.0]]), 1, CONTEXT)


def test_a_non_integer_top_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="top_k must be an integer or None"):
        generate(build_model(), prompt(), 1, CONTEXT, top_k=2.5)  # type: ignore[arg-type]


def test_a_bool_top_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="top_k must be an integer or None"):
        generate(build_model(), prompt(), 1, CONTEXT, top_k=True)
