"""CPU smoke tests for :mod:`from_scratch_lib.book1.modules`.

These tests import the module itself (never the notebook) and pin down the
contract that ``INTERFACES.md`` promises to every later chapter: shapes survive,
normalization removes the mean and the variance along the last axis, the
activation matches its closed form, the block is *pre*-normalized with two
additive shortcuts, and a bad configuration fails loudly instead of silently
building a model that cannot train.

Everything runs offline on CPU in well under a second.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from from_scratch_lib.book1.modules import (
    EXPANSION_FACTOR,
    GELU,
    FeedForward,
    LayerNorm,
    TransformerBlock,
)

CFG = {
    "emb_dim": 16,
    "context_length": 8,
    "n_heads": 4,
    "drop_rate": 0.0,
    "qkv_bias": False,
}


def _cfg(**overrides: object) -> dict:
    """Return a copy of ``CFG`` with ``overrides`` applied."""
    merged = dict(CFG)
    merged.update(overrides)
    return merged


# ---------------------------------------------------------------------------
# LayerNorm
# ---------------------------------------------------------------------------
def test_layer_norm_has_one_learnable_scale_and_shift_per_feature() -> None:
    layer = LayerNorm(6)
    assert isinstance(layer.scale, nn.Parameter)
    assert isinstance(layer.shift, nn.Parameter)
    assert layer.scale.shape == (6,)
    assert layer.shift.shape == (6,)
    assert torch.equal(layer.scale, torch.ones(6))
    assert torch.equal(layer.shift, torch.zeros(6))
    assert [name for name, _ in layer.named_parameters()] == ["scale", "shift"]


def test_layer_norm_normalizes_the_last_axis_of_a_2d_input() -> None:
    torch.manual_seed(0)
    layer = LayerNorm(5)
    x = torch.randn(4, 5)
    out = layer(x)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert torch.allclose(out.mean(dim=-1), torch.zeros(4), atol=1e-6)
    assert torch.allclose(out.var(dim=-1, unbiased=False), torch.ones(4), atol=1e-4)


def test_layer_norm_works_on_a_token_grid_and_preserves_every_shape() -> None:
    torch.manual_seed(0)
    layer = LayerNorm(8)
    x = torch.randn(2, 5, 8)
    out = layer(x)
    assert out.shape == (2, 5, 8)
    # Normalization happens over the last axis only: each of the 10 tokens is
    # centred on its own, no information crosses tokens.
    assert torch.allclose(out.mean(dim=-1), torch.zeros(2, 5), atol=1e-6)


def test_layer_norm_uses_the_biased_variance() -> None:
    x = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]])
    layer = LayerNorm(5, eps=1e-5)
    out = layer(x)
    biased = x.var(dim=-1, unbiased=False, keepdim=True)
    expected = (x - x.mean(dim=-1, keepdim=True)) / torch.sqrt(biased + 1e-5)
    assert torch.allclose(out, expected)


def test_layer_norm_scale_and_shift_are_applied_after_normalizing() -> None:
    torch.manual_seed(0)
    layer = LayerNorm(6)
    x = torch.randn(3, 6)
    with torch.no_grad():
        layer.scale.fill_(2.0)
        layer.shift.fill_(1.0)
    out = layer(x)
    assert torch.allclose(out.mean(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(out.var(dim=-1, unbiased=False), torch.full((3,), 4.0), atol=1e-3)


def test_layer_norm_survives_a_constant_row_because_of_eps() -> None:
    layer = LayerNorm(4, eps=1e-5)
    out = layer(torch.full((2, 4), 3.0))
    assert torch.isfinite(out).all()
    assert torch.allclose(out, torch.zeros(2, 4), atol=1e-3)


def test_layer_norm_gradients_flow_to_scale_shift_and_input() -> None:
    torch.manual_seed(0)
    layer = LayerNorm(4)
    x = torch.randn(2, 4, requires_grad=True)
    layer(x).pow(2).sum().backward()
    assert x.grad is not None
    assert layer.scale.grad is not None
    assert layer.shift.grad is not None
    assert torch.isfinite(layer.scale.grad).all()


def test_layer_norm_rejects_bad_construction() -> None:
    with pytest.raises(ValueError, match="emb_dim must be a positive integer, got 0"):
        LayerNorm(0)
    with pytest.raises(ValueError, match="eps must be positive, got 0"):
        LayerNorm(4, eps=0.0)


# ---------------------------------------------------------------------------
# GELU
# ---------------------------------------------------------------------------
def test_gelu_matches_the_tanh_closed_form_elementwise() -> None:
    gelu = GELU()
    x = torch.linspace(-4.0, 4.0, 33)
    expected = 0.5 * x * (1 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))
    assert torch.allclose(gelu(x), expected, atol=0, rtol=0)


def test_gelu_agrees_with_torch_native_tanh_approximation() -> None:
    gelu = GELU()
    x = torch.linspace(-5.0, 5.0, 101)
    assert torch.allclose(gelu(x), nn.GELU(approximate="tanh")(x), atol=1e-6)


def test_gelu_has_no_parameters_and_keeps_shape_and_dtype() -> None:
    gelu = GELU()
    assert list(gelu.parameters()) == []
    x = torch.randn(2, 3, 5, dtype=torch.float32)
    assert gelu(x).shape == (2, 3, 5)
    assert gelu(x).dtype == torch.float32


def test_gelu_keeps_a_nonzero_gradient_on_the_negative_side() -> None:
    gelu = GELU()
    x = torch.tensor([-2.0, -1.0], requires_grad=True)
    gelu(x).sum().backward()
    relu_input = x.detach().clone().requires_grad_(True)
    nn.ReLU()(relu_input).sum().backward()
    # A rectifier is exactly flat below zero; GELU is not, which is the whole
    # reason the block below can keep a gradient in a deep stack.
    assert torch.equal(relu_input.grad, torch.zeros(2))
    assert (x.grad < 0).all()


# ---------------------------------------------------------------------------
# FeedForward
# ---------------------------------------------------------------------------
def test_feed_forward_widens_then_narrows_back() -> None:
    cfg = _cfg(emb_dim=8)
    ffn = FeedForward(cfg)
    first, middle, last = ffn.layers[0], ffn.layers[1], ffn.layers[2]
    assert first.out_features == EXPANSION_FACTOR * 8
    assert isinstance(middle, GELU)
    assert last.out_features == 8
    x = torch.randn(2, 3, 8)
    assert ffn(x).shape == (2, 3, 8)


def test_feed_forward_transforms_each_position_independently() -> None:
    cfg = _cfg(emb_dim=8)
    ffn = FeedForward(cfg)
    ffn.eval()
    x = torch.randn(1, 4, 8)
    whole = ffn(x)
    single = ffn(x[:, 2:3, :])
    assert torch.allclose(whole[:, 2:3, :], single, atol=1e-6)


def test_feed_forward_rejects_a_config_without_emb_dim() -> None:
    with pytest.raises(ValueError, match="missing the required key 'emb_dim'"):
        FeedForward({"context_length": 8})
    with pytest.raises(ValueError, match=r"cfg\['emb_dim'\] must be positive, got 0"):
        FeedForward({"emb_dim": 0})


# ---------------------------------------------------------------------------
# TransformerBlock
# ---------------------------------------------------------------------------
def test_block_preserves_the_token_grid_shape() -> None:
    block = TransformerBlock(_cfg())
    x = torch.randn(2, 5, 16)
    out = block(x)
    assert out.shape == (2, 5, 16)
    assert out.dtype == x.dtype
    assert block.emb_dim == 16
    assert block.context_length == 8


def test_block_is_deterministic_in_eval_mode() -> None:
    torch.manual_seed(0)
    block = TransformerBlock(_cfg(drop_rate=0.5))
    block.eval()
    x = torch.randn(2, 4, 16)
    with torch.no_grad():
        first, second = block(x), block(x)
    assert torch.equal(first, second)


def test_block_is_pre_normalized_with_two_additive_shortcuts() -> None:
    """Zero every parameter and the block must return its input untouched."""
    block = TransformerBlock(_cfg())
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.zero_()
    block.eval()
    x = torch.randn(2, 4, 16)
    with torch.no_grad():
        out = block(x)
    # Both sub-layers emit zeros here, so an output equal to the input proves
    # that *both* shortcuts are plain additions of the unnormalized input.
    assert torch.equal(out, x)


def test_block_normalizes_before_the_sublayers() -> None:
    block = TransformerBlock(_cfg())
    block.eval()
    x = torch.randn(2, 4, 16)
    seen: dict[str, torch.Tensor] = {}

    def grab(name: str):
        def hook(_module, inputs, output):
            seen[f"{name}_in"] = inputs[0].detach().clone()
            seen[f"{name}_out"] = output.detach().clone()

        return hook

    handles = [
        block.norm1.register_forward_hook(grab("norm1")),
        block.att.register_forward_hook(grab("att")),
        block.norm2.register_forward_hook(grab("norm2")),
        block.ff.register_forward_hook(grab("ff")),
    ]
    try:
        with torch.no_grad():
            block(x)
    finally:
        for handle in handles:
            handle.remove()
    # Pre-normalization: each sub-layer sees a normalized copy, while the
    # shortcut adds the *unnormalized* input back after the sub-layer.
    assert torch.allclose(seen["norm1_in"], x)
    assert torch.allclose(seen["att_in"], seen["norm1_out"], atol=1e-6)
    assert torch.allclose(seen["norm2_in"], seen["att_out"] + x, atol=1e-6)
    assert torch.allclose(seen["ff_in"], seen["norm2_out"], atol=1e-6)


def test_block_sends_a_gradient_all_the_way_back_to_its_input() -> None:
    torch.manual_seed(0)
    block = TransformerBlock(_cfg())
    x = torch.randn(2, 4, 16, requires_grad=True)
    block(x).sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    # The shortcuts carry a derivative of 1 straight through both sub-layers.
    assert x.grad.abs().mean() > 0.5
    assert all(p.grad is not None for p in block.parameters())


def test_block_rejects_a_sequence_longer_than_its_context() -> None:
    block = TransformerBlock(_cfg(context_length=4))
    with pytest.raises(ValueError, match="sequence of 5 tokens exceeds context_length 4"):
        block(torch.randn(1, 5, 16))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"emb_dim": 12, "n_heads": 5}, "must be divisible by"),
        ({"drop_rate": 1.0}, r"cfg\['drop_rate'\] must be in \[0, 1\), got 1.0"),
        ({"n_heads": 0}, r"cfg\['n_heads'\] must be positive, got 0"),
        ({"context_length": 0}, r"cfg\['context_length'\] must be positive, got 0"),
        ({"emb_dim": 0}, r"cfg\['emb_dim'\] must be positive, got 0"),
    ],
)
def test_block_validates_its_configuration(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TransformerBlock(_cfg(**overrides))


def test_block_names_every_missing_config_key() -> None:
    with pytest.raises(ValueError, match="missing required keys"):
        TransformerBlock({"emb_dim": 16, "context_length": 8})


def test_block_bias_switch_changes_the_projection_parameters() -> None:
    without = TransformerBlock(_cfg(qkv_bias=False))
    with_bias = TransformerBlock(_cfg(qkv_bias=True))
    assert without.att.W_query.bias is None
    assert with_bias.att.W_query.bias is not None
    assert with_bias.att.W_query.bias.shape == (16,)
