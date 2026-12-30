"""CPU smoke tests for the promoted LoRA module.

The tests check the four things a shared adapter must guarantee: the forward
pass keeps the wrapped layer's shape contract, wrapping a layer changes nothing
before training, only the low-rank matrices receive gradients, and the
replacement walk hits exactly the named layers.  Everything runs on small tensors
so the whole file finishes in a couple of seconds on CPU.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from from_scratch_lib.book1.gpt import GPTModel
from from_scratch_lib.book1.lora import (
    DEFAULT_TARGET_NAMES,
    LoRALinear,
    apply_lora,
    lora_parameters,
    mark_only_lora_trainable,
)

TINY_CFG = {
    "vocab_size": 24,
    "context_length": 8,
    "emb_dim": 16,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}


class TinyClassifier(nn.Module):
    """A miniature stand-in for one transformer block plus a classifier head."""

    def __init__(self) -> None:
        super().__init__()
        self.W_query = nn.Linear(8, 8, bias=False)
        self.W_key = nn.Linear(8, 8, bias=False)
        self.W_value = nn.Linear(8, 8, bias=False)
        self.out_proj = nn.Linear(8, 8, bias=False)
        self.mlp = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
        self.head = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.out_proj(self.W_value(self.W_query(x) + self.W_key(x)))
        return self.head(self.mlp(x) + x)


def _tiny_linear(in_features: int = 8, out_features: int = 6) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(in_features, out_features)


# --------------------------------------------------------------------------- #
# LoRALinear
# --------------------------------------------------------------------------- #


def test_forward_matches_base_layer_at_initialization() -> None:
    torch.manual_seed(1)
    base = _tiny_linear()
    adapter = LoRALinear(base, rank=2, alpha=4.0)
    x = torch.randn(3, 8)
    assert adapter(x).shape == (3, 6)
    assert torch.equal(adapter(x), base(x))
    assert torch.all(adapter.lora_B == 0)


def test_adapter_matrices_have_low_rank_shapes() -> None:
    base = _tiny_linear(8, 6)
    adapter = LoRALinear(base, rank=3, alpha=6.0)
    assert adapter.lora_A.shape == (8, 3)
    assert adapter.lora_B.shape == (3, 6)
    assert adapter.rank == 3
    assert adapter.in_features == 8
    assert adapter.out_features == 6
    # kaiming_uniform_ reads fan_in from a 2-D tensor's *second* dimension, so
    # for an (in_features, rank) matrix the bound is 1 / sqrt(rank).
    bound = 1.0 / math.sqrt(3)
    assert float(adapter.lora_A.detach().abs().max()) <= bound
    assert bool((adapter.lora_A != 0).any())


def test_base_layer_is_frozen_and_adapters_are_trainable() -> None:
    base = _tiny_linear()
    adapter = LoRALinear(base, rank=2)
    assert all(not p.requires_grad for p in adapter.base.parameters())
    assert adapter.lora_A.requires_grad
    assert adapter.lora_B.requires_grad


def test_zero_b_means_no_change_until_training_moves_it() -> None:
    base = _tiny_linear()
    adapter = LoRALinear(base, rank=2, alpha=2.0)
    x = torch.randn(4, 8)
    before = adapter(x).clone()
    with torch.no_grad():
        adapter.lora_B.normal_(0, 0.1)
    assert not torch.equal(adapter(x), before)


def test_only_adapter_matrices_receive_gradients() -> None:
    base = _tiny_linear()
    adapter = LoRALinear(base, rank=2, alpha=2.0)
    adapter(torch.randn(5, 8)).sum().backward()
    assert adapter.lora_A.grad is not None
    assert adapter.lora_A.grad.shape == adapter.lora_A.shape
    assert adapter.lora_B.grad is not None
    assert adapter.lora_B.grad.shape == adapter.lora_B.shape
    assert all(p.grad is None for p in adapter.base.parameters())


def test_forward_rejects_a_wrong_input_width() -> None:
    adapter = LoRALinear(_tiny_linear(8, 6), rank=2)
    with pytest.raises(ValueError, match="in_features=8"):
        adapter(torch.randn(2, 5))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rank": 0}, "rank must be a positive integer"),
        ({"alpha": 0.0}, "alpha must be a positive number"),
        ({"dropout": 1.0}, "dropout must be in"),
    ],
)
def test_invalid_construction_raises_value_error(
    kwargs: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        LoRALinear(_tiny_linear(), **kwargs)


def test_non_linear_base_is_rejected() -> None:
    with pytest.raises(ValueError, match="base must be a torch.nn.Linear"):
        LoRALinear(nn.Identity(), rank=2)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# apply_lora / lora_parameters / mark_only_lora_trainable
# --------------------------------------------------------------------------- #


def test_apply_lora_replaces_only_named_attention_projections() -> None:
    model = TinyClassifier()
    replaced = apply_lora(model, rank=2, alpha=4.0)
    assert replaced == 4
    assert all(isinstance(getattr(model, name), LoRALinear) for name in DEFAULT_TARGET_NAMES)
    assert isinstance(model.mlp[0], nn.Linear)
    assert isinstance(model.head, nn.Linear)


def test_apply_lora_can_also_target_the_mlp_by_index_name() -> None:
    model = TinyClassifier()
    attention = apply_lora(model, rank=2, alpha=4.0)
    extra = apply_lora(model, rank=2, alpha=4.0, target_names=("0", "2"))
    assert (attention, extra) == (4, 2)
    assert isinstance(model.mlp[0], LoRALinear)
    assert isinstance(model.mlp[2], LoRALinear)
    assert isinstance(model.mlp[1], nn.GELU)


def test_second_call_does_not_wrap_an_adapter_inside_an_adapter() -> None:
    model = TinyClassifier()
    apply_lora(model, rank=2, alpha=4.0)
    # A LoRALinear is not an nn.Linear, so the walk only reaches its frozen
    # ``base`` child, whose attribute name is not a target: nothing is wrapped
    # a second time.
    assert apply_lora(model, rank=2, alpha=4.0) == 0
    assert isinstance(model.W_query, LoRALinear)
    assert isinstance(model.W_query.base, nn.Linear)


def test_apply_lora_returns_zero_when_no_name_matches() -> None:
    assert apply_lora(TinyClassifier(), rank=2, target_names=("nothing_here",)) == 0


def test_apply_lora_validates_its_arguments_before_touching_the_model() -> None:
    model = TinyClassifier()
    with pytest.raises(ValueError, match="rank must be a positive integer"):
        apply_lora(model, rank=0)
    with pytest.raises(ValueError, match="alpha must be a positive number"):
        apply_lora(model, alpha=-1.0)
    assert isinstance(model.W_query, nn.Linear)


def test_lora_parameters_returns_two_tensors_per_adapter() -> None:
    model = TinyClassifier()
    replaced = apply_lora(model, rank=2, alpha=4.0)
    parameters = lora_parameters(model)
    assert len(parameters) == 2 * replaced
    assert all(isinstance(p, nn.Parameter) for p in parameters)
    assert lora_parameters(TinyClassifier()) == []


def test_mark_only_lora_trainable_leaves_exactly_the_adapters() -> None:
    model = TinyClassifier()
    replaced = apply_lora(model, rank=2, alpha=4.0)
    mark_only_lora_trainable(model)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == 2 * replaced
    assert all("lora_" in name for name in trainable)
    expected = sum(p.numel() for p in lora_parameters(model))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected


# --------------------------------------------------------------------------- #
# Integration with the GPT model
# --------------------------------------------------------------------------- #


def _tiny_gpt() -> GPTModel:
    torch.manual_seed(123)
    return GPTModel(TINY_CFG)


def test_adapting_a_gpt_is_a_no_op_at_initialization() -> None:
    model = _tiny_gpt().eval()
    ids = torch.randint(0, TINY_CFG["vocab_size"], (2, 6))
    with torch.no_grad():
        before = model(ids).clone()
    replaced = apply_lora(model, rank=4, alpha=8.0)
    assert replaced == 4 * TINY_CFG["n_layers"]
    with torch.no_grad():
        after = model(ids)
    assert before.shape == after.shape
    assert torch.equal(before, after)


def test_adapting_a_gpt_keeps_parameter_count_under_control() -> None:
    model = _tiny_gpt()
    total = sum(p.numel() for p in model.parameters())
    apply_lora(model, rank=4, alpha=8.0, target_names=(*DEFAULT_TARGET_NAMES, "out_head"))
    mark_only_lora_trainable(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0 < trainable < total


def test_adapter_training_touches_only_the_adapters() -> None:
    model = _tiny_gpt()
    apply_lora(model, rank=4, alpha=8.0)
    mark_only_lora_trainable(model)
    base_snapshot = {name: p.clone() for name, p in model.named_parameters() if "lora_" not in name}
    optimizer = torch.optim.AdamW(lora_parameters(model), lr=1e-2)
    ids = torch.randint(0, TINY_CFG["vocab_size"], (2, 6))
    loss = model(ids).float().pow(2).mean()
    loss.backward()
    optimizer.step()
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            assert torch.equal(parameter, base_snapshot[name]), f"{name} changed"


def test_adapters_are_deterministic_for_a_fixed_seed() -> None:
    first = _tiny_gpt()
    torch.manual_seed(7)
    apply_lora(first, rank=4, alpha=8.0)
    second = _tiny_gpt()
    torch.manual_seed(7)
    apply_lora(second, rank=4, alpha=8.0)
    for left, right in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(left, right)
