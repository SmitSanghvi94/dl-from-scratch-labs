"""CPU smoke tests for :mod:`from_scratch_lib.book1.transformer`.

These tests import the module itself (never the notebook) and pin down the
contract that ``INTERFACES.md`` promises to every later chapter: a position
table that is fixed data rather than learned weights, a classifier whose output
is one logit row per sequence, a masked mean-pool that truly ignores padded
positions, gradients that reach every trainable tensor, and loud ``ValueError``
failures instead of silent nonsense.

Everything runs offline on CPU in well under a second.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from from_scratch_lib.book1.transformer import (
    PAD_TOKEN_ID,
    PositionalEncoding,
    TransformerClassifier,
)

CONTEXT = 8
EMB_DIM = 8
HEADS = 2
LAYERS = 1
VOCAB = 20
CLASSES = 2


def build_positional(**overrides: Any) -> PositionalEncoding:
    """Return a small positional encoder with ``overrides`` applied."""
    kwargs: dict[str, Any] = {"context_length": CONTEXT, "emb_dim": EMB_DIM}
    kwargs.update(overrides)
    return PositionalEncoding(**kwargs)


def build_classifier(**overrides: Any) -> TransformerClassifier:
    """Return a small classifier with ``overrides`` applied."""
    kwargs: dict[str, Any] = {
        "vocab_size": VOCAB,
        "context_length": CONTEXT,
        "emb_dim": EMB_DIM,
        "n_heads": HEADS,
        "n_layers": LAYERS,
        "num_classes": CLASSES,
        "drop_rate": 0.0,
    }
    kwargs.update(overrides)
    return TransformerClassifier(**kwargs)


def batch(rows: int = 2, length: int = 5) -> torch.Tensor:
    """A deterministic batch of token ids in ``[2, VOCAB)`` with no padding."""
    generator = torch.Generator().manual_seed(7)
    return torch.randint(2, VOCAB, (rows, length), dtype=torch.int64, generator=generator)


# ---------------------------------------------------------------------------
# PositionalEncoding: shape, values, buffer status
# ---------------------------------------------------------------------------
def test_forward_preserves_shape_dtype_and_device() -> None:
    module = build_positional()
    x = torch.randn(2, 5, EMB_DIM)
    out = module(x)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device == x.device


def test_the_table_is_a_registered_buffer_not_a_parameter() -> None:
    module = build_positional()
    buffers = dict(module.named_buffers())
    assert "pe" in buffers
    assert "pe" in module.state_dict()
    assert all("pe" not in name for name, _ in module.named_parameters())
    assert module.pe.requires_grad is False
    assert module.pe.grad is None


def test_the_table_has_one_row_per_position_and_one_column_per_feature() -> None:
    module = build_positional(context_length=6, emb_dim=4)
    assert module.pe.shape == (1, 6, 4)


def test_the_table_is_deterministic_across_instances() -> None:
    first = build_positional()
    second = build_positional()
    assert torch.equal(first.pe, second.pe)


def test_the_table_matches_the_sine_cosine_definition() -> None:
    module = build_positional(context_length=6, emb_dim=4)
    positions = torch.arange(6, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, 4, 2, dtype=torch.float32) * (-math.log(10000.0) / 4))
    expected = torch.zeros(6, 4)
    expected[:, 0::2] = torch.sin(positions * frequencies)
    expected[:, 1::2] = torch.cos(positions * frequencies)
    assert torch.allclose(module.pe[0], expected, atol=1e-6)


def test_position_zero_is_the_alternating_zero_one_row() -> None:
    module = build_positional()
    row = module.pe[0, 0]
    assert torch.allclose(row[0::2], torch.zeros(EMB_DIM // 2))
    assert torch.allclose(row[1::2], torch.ones(EMB_DIM // 2))


def test_every_row_has_the_same_norm_because_sin_squared_plus_cos_squared_is_one() -> None:
    module = build_positional(context_length=32, emb_dim=8)
    norms = module.pe[0].norm(dim=-1)
    assert torch.allclose(norms, torch.full((32,), math.sqrt(8 / 2)), atol=1e-5)


def test_an_odd_width_still_builds_and_runs() -> None:
    module = build_positional(emb_dim=5)
    assert module.pe.shape == (1, CONTEXT, 5)
    x = torch.zeros(1, 3, 5)
    assert torch.allclose(module(x), module.pe[:, :3])


def test_a_shorter_sequence_uses_the_leading_rows_of_the_table() -> None:
    module = build_positional()
    x = torch.zeros(3, 2, EMB_DIM)
    assert torch.allclose(module(x), module.pe[:, :2].expand(3, -1, -1))


def test_the_input_is_not_modified_in_place() -> None:
    module = build_positional()
    x = torch.randn(1, 4, EMB_DIM)
    copy = x.clone()
    module(x)
    assert torch.equal(x, copy)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"context_length": 0}, "context_length must be a positive integer, got 0"),
        ({"emb_dim": 0}, "emb_dim must be a positive integer, got 0"),
        ({"context_length": True}, "context_length must be a positive integer, got True"),
        ({"emb_dim": 1.5}, "emb_dim must be a positive integer, got 1.5"),
    ],
)
def test_bad_construction_reports_the_offending_value(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_positional(**overrides)


def test_a_two_dimensional_input_is_rejected() -> None:
    module = build_positional()
    with pytest.raises(ValueError, match=r"x must have shape \(B, T, C\)"):
        module(torch.randn(4, EMB_DIM))


def test_the_wrong_width_is_rejected_instead_of_broadcasting() -> None:
    module = build_positional()
    with pytest.raises(ValueError, match="x has width 12 but the encoding width is 8"):
        module(torch.randn(1, 4, 12))


def test_a_sequence_longer_than_the_context_is_rejected() -> None:
    module = build_positional(context_length=4)
    with pytest.raises(ValueError, match="sequence of 5 tokens exceeds context_length 4"):
        module(torch.randn(1, 5, EMB_DIM))


# ---------------------------------------------------------------------------
# TransformerClassifier: shapes and the pooling rule
# ---------------------------------------------------------------------------
def test_output_is_one_logit_row_per_sequence() -> None:
    module = build_classifier()
    out = module(batch(rows=3, length=5))
    assert out.shape == (3, CLASSES)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_training_mode_dropout_changes_the_result_but_eval_mode_does_not() -> None:
    module = build_classifier(drop_rate=0.5)
    ids = batch()
    module.train()
    assert not torch.allclose(module(ids), module(ids))
    module.eval()
    with torch.no_grad():
        assert torch.equal(module(ids), module(ids))


def test_zero_dropout_is_identical_in_train_and_eval_mode() -> None:
    module = build_classifier(drop_rate=0.0)
    ids = batch()
    module.train()
    train_out = module(ids)
    module.eval()
    with torch.no_grad():
        # PyTorch may take a fused attention kernel in eval mode, so the two
        # paths agree numerically rather than bit-for-bit.
        assert torch.allclose(train_out, module(ids), atol=1e-6)


def test_appending_padding_does_not_change_the_logits() -> None:
    module = build_classifier()
    module.eval()
    ids = batch(rows=2, length=5)
    padded = torch.cat([ids, torch.full((2, 3), PAD_TOKEN_ID, dtype=torch.int64)], dim=1)
    with torch.no_grad():
        assert padded.shape == (2, 8)
        assert torch.allclose(module(ids), module(padded), atol=1e-6)


def test_padding_is_excluded_from_the_mean_pool() -> None:
    module = build_classifier(drop_rate=0.0)
    module.eval()
    with_pad = torch.tensor([[3, 4, 5, PAD_TOKEN_ID, PAD_TOKEN_ID]])
    # Turning one padding position into a real word must change the pooled
    # vector, while re-running the original ids must reproduce it exactly.
    more_words = torch.tensor([[3, 4, 5, 9, PAD_TOKEN_ID]])
    with torch.no_grad():
        first = module(with_pad)
        assert not torch.allclose(first, module(more_words))
        assert torch.equal(first, module(with_pad.clone()))


def test_a_row_of_pure_padding_is_rejected() -> None:
    module = build_classifier()
    ids = torch.tensor([[3, 4, 5], [PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID]])
    with pytest.raises(ValueError, match="every row needs at least one non-pad token"):
        module(ids)


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------
def test_gradients_reach_every_parameter() -> None:
    module = build_classifier(drop_rate=0.0)
    module(batch()).pow(2).sum().backward()
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_gradients_do_not_touch_the_position_table() -> None:
    module = build_classifier()
    module(batch()).sum().backward()
    assert module.pos_enc.pe.grad is None


def test_the_token_embedding_rows_that_were_used_get_gradients() -> None:
    module = build_classifier(drop_rate=0.0)
    ids = torch.tensor([[3, 4, 5, 6]])
    module(ids).pow(2).sum().backward()
    grad = module.tok_emb.weight.grad
    assert grad is not None
    used = [3, 4, 5, 6]
    assert grad[used].abs().sum() > 0
    untouched = [index for index in range(VOCAB) if index not in used]
    assert torch.equal(grad[untouched], torch.zeros(len(untouched), EMB_DIM))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_emb_dim_must_be_divisible_by_n_heads() -> None:
    with pytest.raises(ValueError, match="emb_dim must be divisible by n_heads"):
        build_classifier(emb_dim=9, n_heads=2)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"vocab_size": 0}, "vocab_size must be a positive integer, got 0"),
        ({"context_length": 0}, "context_length must be a positive integer, got 0"),
        ({"emb_dim": 0}, "emb_dim must be a positive integer, got 0"),
        ({"n_heads": 0}, "n_heads must be a positive integer, got 0"),
        ({"n_layers": 0}, "n_layers must be a positive integer, got 0"),
        ({"num_classes": 0}, "num_classes must be a positive integer, got 0"),
        ({"n_heads": True}, "n_heads must be a positive integer, got True"),
        ({"drop_rate": 1.0}, r"drop_rate must be in \[0, 1\), got 1.0"),
        ({"drop_rate": -0.1}, r"drop_rate must be in \[0, 1\), got -0.1"),
    ],
)
def test_bad_classifier_construction_reports_the_offending_value(
    overrides: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_classifier(**overrides)


def test_a_one_dimensional_batch_is_rejected() -> None:
    module = build_classifier()
    with pytest.raises(ValueError, match=r"in_idx must have shape \(B, T\)"):
        module(torch.tensor([3, 4, 5]))


def test_a_float_batch_is_rejected() -> None:
    module = build_classifier()
    with pytest.raises(ValueError, match="in_idx must hold integer token ids"):
        module(torch.tensor([[3.0, 4.0, 5.0]]))


def test_a_batch_longer_than_the_context_is_rejected() -> None:
    module = build_classifier(context_length=4)
    with pytest.raises(ValueError, match="sequence of 5 tokens exceeds context_length 4"):
        module(torch.tensor([[3, 4, 5, 6, 7]]))


def test_a_token_id_outside_the_vocabulary_is_rejected() -> None:
    module = build_classifier()
    with pytest.raises(ValueError, match=r"token ids must lie in \[0, 20\)"):
        module(torch.tensor([[3, VOCAB]]))


def test_the_classifier_exposes_the_configured_shapes() -> None:
    module = build_classifier(n_layers=2)
    assert len(module.blocks) == 2
    assert module.tok_emb.weight.shape == (VOCAB, EMB_DIM)
    assert module.out_head.weight.shape == (CLASSES, EMB_DIM)
    assert "pos_enc.pe" in module.state_dict()
