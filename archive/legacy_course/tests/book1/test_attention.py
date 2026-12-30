"""CPU smoke tests for :mod:`from_scratch_lib.book1.attention`.

These tests import the module itself (never the notebook) and pin down the
contract that ``INTERFACES.md`` promises to every later chapter: the token grid
survives with the requested output width, the causal mask is a registered bool
buffer that really hides the future, the head split is equivalent to running one
narrow attention per head, dropout only fires in training mode, gradients reach
every parameter, and a bad configuration fails loudly instead of building a
module that silently forgets its past or looks at its future.

Everything runs offline on CPU in well under a second.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

from from_scratch_lib.book1.attention import MultiHeadAttention

D_IN = 12
D_OUT = 12
CONTEXT = 8
HEADS = 3


def build(**overrides: Any) -> MultiHeadAttention:
    """Return a small attention module with ``overrides`` applied."""
    kwargs: dict[str, Any] = {
        "d_in": D_IN,
        "d_out": D_OUT,
        "context_length": CONTEXT,
        "num_heads": HEADS,
        "dropout": 0.0,
        "qkv_bias": False,
    }
    kwargs.update(overrides)
    return MultiHeadAttention(**kwargs)


def reference_attention(module: MultiHeadAttention, x: torch.Tensor) -> torch.Tensor:
    """Recompute the module's output the slow, explicit way.

    One head at a time: project, slice the head's ``head_dim`` columns, score,
    mask, softmax, average, concatenate, project.  If this agrees with
    :meth:`MultiHeadAttention.forward` the reshaping trick is not changing the
    arithmetic.
    """
    batch_size, num_tokens, _ = x.shape
    queries = module.W_query(x)
    keys = module.W_key(x)
    values = module.W_value(x)
    causal = module.mask[:num_tokens, :num_tokens]
    per_head = []
    for head in range(module.num_heads):
        start = head * module.head_dim
        stop = start + module.head_dim
        q = queries[..., start:stop]
        k = keys[..., start:stop]
        v = values[..., start:stop]
        scores = q @ k.transpose(-2, -1)
        scores = scores.masked_fill(causal, -torch.inf)
        weights = torch.softmax(scores / module.head_dim**0.5, dim=-1)
        per_head.append(weights @ v)
    return module.out_proj(torch.cat(per_head, dim=-1))


# ---------------------------------------------------------------------------
# Shapes, dtypes, and the head split
# ---------------------------------------------------------------------------
def test_forward_preserves_batch_and_time_and_returns_d_out() -> None:
    torch.manual_seed(0)
    module = build()
    x = torch.randn(2, 5, D_IN)
    out = module(x)
    assert out.shape == (2, 5, D_OUT)
    assert out.dtype == x.dtype
    assert out.device == x.device


def test_d_out_can_differ_from_d_in() -> None:
    torch.manual_seed(0)
    module = build(d_out=8, num_heads=2)
    x = torch.randn(1, 4, D_IN)
    assert module(x).shape == (1, 4, 8)
    assert module.head_dim == 4


def test_head_dim_is_d_out_over_num_heads() -> None:
    module = build(d_out=12, num_heads=4)
    assert module.head_dim == 3
    assert module.num_heads * module.head_dim == module.d_out


def test_splitting_into_heads_matches_one_narrow_attention_per_head() -> None:
    torch.manual_seed(0)
    module = build()
    x = torch.randn(2, 6, D_IN)
    module.eval()
    with torch.no_grad():
        fused = module(x)
        slow = reference_attention(module, x)
    assert torch.allclose(fused, slow, atol=1e-6)


def test_a_different_number_of_heads_gives_a_different_result() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 5, D_IN)
    three = build(num_heads=3).eval()
    two = build(num_heads=2).eval()
    with torch.no_grad():
        assert not torch.allclose(three(x), two(x))


def test_the_output_projection_is_applied_after_the_heads() -> None:
    torch.manual_seed(0)
    module = build()
    x = torch.randn(1, 4, D_IN)
    module.eval()
    with torch.no_grad():
        assert module.out_proj.weight.shape == (D_OUT, D_OUT)
        # A zeroed output projection can only return zeros, whatever the heads
        # computed, which proves it sits at the very end of the forward pass.
        module.out_proj.weight.zero_()
        module.out_proj.bias.zero_()
        assert torch.equal(module(x), torch.zeros(1, 4, D_OUT))


# ---------------------------------------------------------------------------
# The causal mask
# ---------------------------------------------------------------------------
def test_mask_is_a_registered_bool_buffer_of_the_full_context() -> None:
    module = build()
    buffers = dict(module.named_buffers())
    assert "mask" in buffers
    assert module.mask.dtype is torch.bool
    assert module.mask.shape == (CONTEXT, CONTEXT)
    assert "mask" in module.state_dict()
    assert all("mask" not in name for name, _ in module.named_parameters())
    assert module.mask.requires_grad is False


def test_mask_is_strictly_upper_triangular() -> None:
    module = build()
    mask = module.mask
    expected = torch.triu(torch.ones(CONTEXT, CONTEXT, dtype=torch.bool), diagonal=1)
    assert torch.equal(mask, expected)
    assert mask.diagonal().sum().item() == 0
    assert mask.triu(diagonal=0).equal(mask)


def test_mask_stays_a_buffer_when_the_module_moves_device() -> None:
    module = build()
    module = module.to("cpu")
    assert module.mask.device.type == "cpu"
    assert module.mask.shape == (CONTEXT, CONTEXT)


def test_position_t_never_reads_positions_after_t() -> None:
    torch.manual_seed(0)
    module = build()
    module.eval()
    x = torch.randn(1, CONTEXT, D_IN)
    with torch.no_grad():
        base = module(x)
        for position in range(CONTEXT):
            edited = x.clone()
            edited[:, position, :] = torch.randn(D_IN) * 10.0
            moved = module(edited)
            # Editing token ``position`` may only change outputs at that token
            # and later; every earlier row must be bit-for-bit untouched.
            assert torch.equal(base[:, :position], moved[:, :position])
            if position < CONTEXT - 1:
                assert not torch.allclose(base[:, position + 1 :], moved[:, position + 1 :])


def test_a_shorter_sequence_uses_a_slice_of_the_same_mask() -> None:
    torch.manual_seed(0)
    module = build(context_length=CONTEXT)
    module.eval()
    short = torch.randn(1, 3, D_IN)
    with torch.no_grad():
        out = module(short)
    assert out.shape == (1, 3, D_OUT)
    assert torch.isfinite(out).all()


def test_an_extra_padding_mask_hides_that_key_everywhere() -> None:
    torch.manual_seed(0)
    module = build()
    module.eval()
    x = torch.randn(1, 5, D_IN)
    padding = torch.zeros(5, 5, dtype=torch.bool)
    padding[:, 2] = True
    with torch.no_grad():
        plain = module(x)
        hidden = module(x, mask=padding)
    # Queries before position 2 never saw key 2 anyway: the causal mask already
    # blocked it, so only later rows may change.
    assert torch.equal(plain[:, :2], hidden[:, :2])
    assert not torch.allclose(plain[:, 3:], hidden[:, 3:])


def test_hiding_every_key_from_a_row_produces_nan_not_an_exception() -> None:
    torch.manual_seed(0)
    module = build()
    module.eval()
    x = torch.randn(1, 4, D_IN)
    hide_everything = torch.ones(4, 4, dtype=torch.bool)
    with torch.no_grad():
        out = module(x, mask=hide_everything)
    # softmax over a row of only -inf is undefined; the module does not rescue
    # the caller from that, so callers must keep at least one visible key.
    assert torch.isnan(out).any()


def test_padding_mask_with_the_wrong_trailing_shape_is_rejected() -> None:
    module = build()
    x = torch.randn(1, 4, D_IN)
    with pytest.raises(ValueError, match=r"mask must end in \(num_tokens, num_tokens\)"):
        module(x, mask=torch.zeros(3, 3, dtype=torch.bool))


# ---------------------------------------------------------------------------
# Dropout and determinism
# ---------------------------------------------------------------------------
def test_eval_mode_is_deterministic() -> None:
    torch.manual_seed(0)
    module = build(dropout=0.5)
    module.eval()
    x = torch.randn(2, 4, D_IN)
    with torch.no_grad():
        first, second = module(x), module(x)
    assert torch.equal(first, second)


def test_dropout_changes_the_result_only_in_training_mode() -> None:
    torch.manual_seed(0)
    module = build(dropout=0.5)
    x = torch.randn(2, 6, D_IN)
    module.train()
    first, second = module(x), module(x)
    assert not torch.allclose(first, second)
    module.eval()
    with torch.no_grad():
        third, fourth = module(x), module(x)
    assert torch.equal(third, fourth)


def test_zero_dropout_is_identical_in_train_and_eval_mode() -> None:
    torch.manual_seed(0)
    module = build(dropout=0.0)
    x = torch.randn(1, 5, D_IN)
    module.train()
    train_out = module(x)
    module.eval()
    with torch.no_grad():
        eval_out = module(x)
    assert torch.equal(train_out, eval_out)


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------
def test_gradients_reach_every_parameter_and_the_input() -> None:
    torch.manual_seed(0)
    module = build(dropout=0.0)
    x = torch.randn(2, 5, D_IN, requires_grad=True)
    module(x).pow(2).sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_gradients_do_not_touch_the_mask_buffer() -> None:
    torch.manual_seed(0)
    module = build()
    module(torch.randn(1, 4, D_IN)).sum().backward()
    assert module.mask.grad is None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_divisibility_is_enforced_with_a_value_error() -> None:
    with pytest.raises(ValueError, match="d_out must be divisible by num_heads"):
        build(d_out=12, num_heads=5)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"d_in": 0}, "d_in must be a positive integer, got 0"),
        ({"d_out": 0}, "d_out must be a positive integer, got 0"),
        ({"context_length": 0}, "context_length must be a positive integer, got 0"),
        ({"num_heads": 0}, "num_heads must be a positive integer, got 0"),
        ({"num_heads": True}, "num_heads must be a positive integer, got True"),
        ({"dropout": 1.0}, r"dropout must be in \[0, 1\), got 1.0"),
        ({"dropout": -0.1}, r"dropout must be in \[0, 1\), got -0.1"),
    ],
)
def test_bad_construction_reports_the_offending_value(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build(**overrides)


def test_wrong_input_width_is_rejected() -> None:
    module = build()
    with pytest.raises(ValueError, match="x has width 5 but this module expects d_in=12"):
        module(torch.randn(1, 4, 5))


def test_a_two_dimensional_input_is_rejected() -> None:
    module = build()
    with pytest.raises(ValueError, match="x must have shape"):
        module(torch.randn(4, D_IN))


def test_a_sequence_longer_than_the_context_is_rejected() -> None:
    module = build(context_length=4)
    with pytest.raises(ValueError, match="sequence of 5 tokens exceeds context_length 4"):
        module(torch.randn(1, 5, D_IN))


# ---------------------------------------------------------------------------
# Bias switch
# ---------------------------------------------------------------------------
def test_qkv_bias_switch_changes_the_projection_parameters() -> None:
    without = build(qkv_bias=False)
    with_bias = build(qkv_bias=True)
    assert without.W_query.bias is None
    assert without.W_key.bias is None
    assert without.W_value.bias is None
    assert with_bias.W_query.bias is not None
    assert with_bias.W_query.bias.shape == (D_OUT,)
    # The output projection always keeps its bias, matching the book's class.
    assert without.out_proj.bias is not None


def test_parameter_count_matches_the_three_projections_plus_output() -> None:
    module = build(qkv_bias=False)
    expected = 3 * D_IN * D_OUT + D_OUT * D_OUT + D_OUT
    assert sum(p.numel() for p in module.parameters()) == expected
    assert isinstance(module.out_proj, nn.Linear)
