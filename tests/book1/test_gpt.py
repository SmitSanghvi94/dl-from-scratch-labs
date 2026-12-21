"""CPU smoke tests for :mod:`from_scratch_lib.book1.gpt`.

These tests import the module itself (never the notebook) and pin down the
contract ``INTERFACES.md`` promises to the rest of the course: a decoder-only
model that maps ``(B, T)`` token ids to ``(B, T, V)`` logits, a parameter counter
that counts a shared tensor once, and a greedy generation loop that returns the
prompt with the new tokens appended.

Everything runs offline on CPU in well under a second.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from from_scratch_lib.book1.gpt import GPTModel, count_parameters, generate_text_simple

VOCAB = 23
CONTEXT = 8
EMB_DIM = 8
HEADS = 2
LAYERS = 2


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


def batch(rows: int = 2, length: int = 5) -> torch.Tensor:
    """A deterministic batch of token ids inside the vocabulary."""
    generator = torch.Generator().manual_seed(7)
    return torch.randint(0, VOCAB, (rows, length), dtype=torch.int64, generator=generator)


# ---------------------------------------------------------------------------
# Shapes and the forward pipeline
# ---------------------------------------------------------------------------
def test_output_is_one_logit_grid_per_sequence_and_position() -> None:
    model = build_model()
    logits = model(batch(rows=3, length=5))
    assert logits.shape == (3, 5, VOCAB)
    assert logits.dtype == torch.float32
    assert logits.device == torch.device("cpu")
    assert torch.isfinite(logits).all()


def test_the_forward_pass_is_the_documented_pipeline() -> None:
    model = build_model()
    ids = batch(rows=2, length=4)
    with torch.no_grad():
        expected = model.tok_emb(ids) + model.pos_emb(torch.arange(4))
        for block in model.trf_blocks:
            expected = block(expected)
        expected = model.out_head(model.final_norm(expected))
        assert torch.equal(model(ids), expected)


def test_every_position_gets_its_own_prediction() -> None:
    model = build_model()
    logits = model(batch(rows=1, length=6))
    # Different positions receive different next-token distributions.
    assert not torch.allclose(logits[0, 0], logits[0, 5])


def test_the_full_context_window_is_accepted() -> None:
    model = build_model()
    assert model(batch(rows=1, length=CONTEXT)).shape == (1, CONTEXT, VOCAB)


def test_same_seed_gives_identical_logits() -> None:
    torch.manual_seed(4)
    first = build_model()
    torch.manual_seed(4)
    second = build_model()
    with torch.no_grad():
        assert torch.equal(first(batch()), second(batch()))


def test_eval_mode_ignores_the_rng_while_train_mode_does_not() -> None:
    model = build_model(drop_rate=0.5)
    ids = batch()
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(ids), model(ids))
        first_train = model.train()(ids)
        second_train = model(ids)
    assert not torch.allclose(first_train, second_train)


def test_the_input_is_not_modified_in_place() -> None:
    model = build_model()
    ids = batch()
    copy = ids.clone()
    model(ids)
    assert torch.equal(ids, copy)


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
def test_the_position_lookup_has_no_batch_axis() -> None:
    model = build_model()
    assert model.pos_emb(torch.arange(5)).shape == (5, EMB_DIM)
    assert model.tok_emb(batch()).shape == (2, 5, EMB_DIM)


def test_a_repeated_token_gets_identical_vectors_and_different_positioned_vectors() -> None:
    model = build_model()
    repeated = torch.full((1, 6), 3, dtype=torch.int64)
    with torch.no_grad():
        vectors = model.tok_emb(repeated)
        positioned = vectors + model.pos_emb(torch.arange(6))
    assert torch.equal(vectors[0, 0], vectors[0, 5])
    assert not torch.equal(positioned[0, 0], positioned[0, 5])


def test_a_shorter_sequence_reuses_the_leading_position_rows() -> None:
    model = build_model()
    ids = batch(rows=1, length=6)
    with torch.no_grad():
        long = model.tok_emb(ids) + model.pos_emb(torch.arange(6))
        short = model.tok_emb(ids[:, :3]) + model.pos_emb(torch.arange(3))
    assert torch.equal(short[0], long[0, :3])


# ---------------------------------------------------------------------------
# Weight tying
# ---------------------------------------------------------------------------
def test_tie_embeddings_makes_one_shared_tensor() -> None:
    model = build_model(tie_embeddings=True)
    assert model.out_head.weight is model.tok_emb.weight
    assert model.out_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_tied_model_is_smaller_by_one_vocabulary_table() -> None:
    untied = build_model()
    tied = build_model(tie_embeddings=True)
    assert count_parameters(untied) - count_parameters(tied) == VOCAB * EMB_DIM


def test_a_tied_tensor_receives_the_sum_of_both_gradient_paths() -> None:
    torch.manual_seed(5)
    untied = build_model()
    with torch.no_grad():
        untied.out_head.weight.copy_(untied.tok_emb.weight)
    tied = build_model(tie_embeddings=True)
    tied.load_state_dict(untied.state_dict())
    tied.out_head.weight = tied.tok_emb.weight
    ids = batch()
    untied(ids).sum().backward()
    tied(ids).sum().backward()
    assert torch.allclose(
        tied.tok_emb.weight.grad,
        untied.tok_emb.weight.grad + untied.out_head.weight.grad,
    )


def test_a_tied_state_dict_lists_more_names_than_there_are_parameters() -> None:
    tied = build_model(tie_embeddings=True)
    names = len(tied.state_dict())
    unique = len(list(tied.parameters()))
    assert names == unique + 1
    assert "tok_emb.weight" in tied.state_dict()
    assert "out_head.weight" in tied.state_dict()


# ---------------------------------------------------------------------------
# count_parameters
# ---------------------------------------------------------------------------
def test_count_parameters_matches_a_manual_sum() -> None:
    model = build_model()
    assert count_parameters(model) == sum(p.numel() for p in model.parameters())


def test_count_parameters_can_ignore_frozen_parameters() -> None:
    model = build_model()
    frozen = model.tok_emb.weight.numel()
    model.tok_emb.weight.requires_grad_(False)
    assert count_parameters(model, trainable_only=True) == count_parameters(model) - frozen


def test_the_parameter_budget_is_the_sum_of_the_five_parts() -> None:
    model = build_model()
    parts = (
        sum(p.numel() for p in model.tok_emb.parameters())
        + sum(p.numel() for p in model.pos_emb.parameters())
        + sum(p.numel() for p in model.trf_blocks.parameters())
        + sum(p.numel() for p in model.final_norm.parameters())
        + sum(p.numel() for p in model.out_head.parameters())
    )
    assert parts == count_parameters(model)
    assert count_parameters(model.trf_blocks[0]) == 840


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def test_generation_returns_the_prompt_plus_the_new_tokens() -> None:
    model = build_model()
    prompt = batch(rows=2, length=3)
    out = generate_text_simple(model, prompt, max_new_tokens=4, context_size=CONTEXT)
    assert out.shape == (2, 7)
    assert out.dtype == torch.int64
    assert torch.equal(out[:, :3], prompt)
    assert bool(out.min() >= 0) and bool(out.max() < VOCAB)


def test_greedy_generation_is_deterministic() -> None:
    model = build_model()
    prompt = batch(rows=1, length=3)
    first = generate_text_simple(model, prompt, max_new_tokens=5, context_size=CONTEXT)
    second = generate_text_simple(model, prompt, max_new_tokens=5, context_size=CONTEXT)
    assert torch.equal(first, second)


def test_generation_appends_one_token_per_step() -> None:
    model = build_model()
    prompt = batch(rows=1, length=2)
    for steps in range(4):
        out = generate_text_simple(model, prompt, max_new_tokens=steps, context_size=CONTEXT)
        assert out.shape == (1, 2 + steps)


def test_zero_new_tokens_returns_the_prompt_itself() -> None:
    model = build_model()
    prompt = batch(rows=1, length=3)
    out = generate_text_simple(model, prompt, max_new_tokens=0, context_size=CONTEXT)
    assert torch.equal(out, prompt)


def test_generation_crops_a_prompt_that_is_longer_than_the_window() -> None:
    model = build_model()
    prompt = batch(rows=1, length=CONTEXT + 3)
    out = generate_text_simple(model, prompt, max_new_tokens=2, context_size=CONTEXT)
    assert out.shape == (1, CONTEXT + 5)
    assert torch.equal(out[:, : CONTEXT + 3], prompt)


def test_a_context_size_below_the_model_window_is_honoured() -> None:
    model = build_model()
    prompt = batch(rows=1, length=5)
    # Only the last three ids reach the model, so the next token equals the one
    # produced from that three-token tail alone.
    out = generate_text_simple(model, prompt, max_new_tokens=1, context_size=3)
    with torch.no_grad():
        expected = model(prompt[:, -3:])[:, -1, :].argmax(dim=-1, keepdim=True)
    assert torch.equal(out[:, -1:], expected)


def test_generation_leaves_no_gradient_on_the_parameters() -> None:
    model = build_model()
    generate_text_simple(model, batch(rows=1, length=3), max_new_tokens=2, context_size=CONTEXT)
    assert all(parameter.grad is None for parameter in model.parameters())


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("vocab_size", "cfg is missing required keys: \\['vocab_size'\\]"),
        ("context_length", "cfg is missing required keys: \\['context_length'\\]"),
    ],
)
def test_a_missing_configuration_key_is_named(missing: str, message: str) -> None:
    config = build_config()
    del config[missing]
    with pytest.raises(ValueError, match=message):
        GPTModel(config)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"vocab_size": 0}, "cfg\\['vocab_size'\\] must be positive, got 0"),
        ({"context_length": 0}, "cfg\\['context_length'\\] must be positive, got 0"),
        ({"emb_dim": 0}, "cfg\\['emb_dim'\\] must be positive, got 0"),
        ({"n_heads": 0}, "cfg\\['n_heads'\\] must be positive, got 0"),
        ({"n_layers": 0}, "cfg\\['n_layers'\\] must be positive, got 0"),
        ({"emb_dim": 9, "n_heads": 2}, "must be divisible by"),
        ({"drop_rate": 1.0}, r"cfg\['drop_rate'\] must be in \[0, 1\), got 1.0"),
        ({"drop_rate": -0.1}, r"cfg\['drop_rate'\] must be in \[0, 1\), got -0.1"),
    ],
)
def test_bad_construction_reports_the_offending_value(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        GPTModel(build_config(**overrides))


def test_a_one_dimensional_batch_is_rejected() -> None:
    model = build_model()
    with pytest.raises(ValueError, match=r"in_idx must have shape \(B, T\)"):
        model(torch.tensor([1, 2, 3]))


def test_a_float_batch_is_rejected() -> None:
    model = build_model()
    with pytest.raises(ValueError, match="in_idx must hold integer token ids"):
        model(torch.tensor([[1.0, 2.0, 3.0]]))


def test_a_sequence_longer_than_the_context_is_rejected() -> None:
    model = build_model()
    with pytest.raises(ValueError, match="sequence of 9 tokens exceeds context_length 8"):
        model(torch.zeros(1, CONTEXT + 1, dtype=torch.int64))


def test_an_empty_sequence_is_rejected() -> None:
    model = build_model()
    with pytest.raises(ValueError, match="at least one token per row"):
        model(torch.zeros(1, 0, dtype=torch.int64))


def test_a_token_id_outside_the_vocabulary_is_rejected() -> None:
    model = build_model()
    with pytest.raises(ValueError, match=r"token ids must lie in \[0, 23\)"):
        model(torch.tensor([[1, VOCAB]]))


def test_a_negative_token_id_is_rejected() -> None:
    model = build_model()
    with pytest.raises(ValueError, match=r"token ids must lie in \[0, 23\)"):
        model(torch.tensor([[1, -1]]))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_new_tokens": -1}, "max_new_tokens must be non-negative, got -1"),
        ({"context_size": 0}, "context_size must be a positive integer, got 0"),
    ],
)
def test_bad_generation_arguments_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    model = build_model()
    call = {"max_new_tokens": 2, "context_size": CONTEXT, **kwargs}
    with pytest.raises(ValueError, match=message):
        generate_text_simple(model, batch(rows=1, length=3), **call)


def test_generation_rejects_a_one_dimensional_prompt() -> None:
    model = build_model()
    with pytest.raises(ValueError, match="idx must be a 2-D integer tensor"):
        generate_text_simple(model, torch.tensor([1, 2, 3]), 1, CONTEXT)


def test_generation_rejects_a_float_prompt() -> None:
    model = build_model()
    with pytest.raises(ValueError, match="idx must be a 2-D integer tensor"):
        generate_text_simple(model, torch.tensor([[1.0, 2.0]]), 1, CONTEXT)


# ---------------------------------------------------------------------------
# The configuration is exposed, and gradients reach every trainable tensor
# ---------------------------------------------------------------------------
def test_the_model_exposes_its_configured_sizes() -> None:
    model = build_model(n_layers=3)
    assert len(model.trf_blocks) == 3
    assert model.tok_emb.weight.shape == (VOCAB, EMB_DIM)
    assert model.pos_emb.weight.shape == (CONTEXT, EMB_DIM)
    assert model.out_head.weight.shape == (VOCAB, EMB_DIM)
    assert model.out_head.bias is None


def test_gradients_reach_every_parameter_of_an_untied_model() -> None:
    model = build_model()
    model(batch()).pow(2).sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_only_the_used_token_rows_receive_gradients() -> None:
    model = build_model()
    ids = torch.tensor([[2, 3, 4]])
    model(ids).pow(2).sum().backward()
    gradient = model.tok_emb.weight.grad
    assert gradient is not None
    assert gradient[[2, 3, 4]].abs().sum() > 0
    unused = [index for index in range(VOCAB) if index not in (2, 3, 4)]
    assert torch.equal(gradient[unused], torch.zeros(len(unused), EMB_DIM))
