"""CPU smoke test for ``from_scratch_lib.book2.qwen3_model`` (M6.6)."""

from __future__ import annotations

import pytest
import torch

from from_scratch_lib.book2.qwen3_model import Qwen3Block, Qwen3Model, count_parameters


def _tiny_cfg(**overrides: object) -> dict[str, object]:
    """A configuration with the same keys and shapes as Qwen3, only small."""
    cfg: dict[str, object] = {
        "vocab_size": 64,
        "context_length": 16,
        "emb_dim": 16,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "rope_theta": 1_000_000.0,
        "qk_norm": True,
        "tie_embeddings": False,
        "hidden_dim": 32,
    }
    cfg.update(overrides)
    return cfg


def _seeded_model(**overrides: object) -> Qwen3Model:
    torch.manual_seed(0)
    return Qwen3Model(_tiny_cfg(**overrides))


def test_forward_shape_dtype_and_finiteness() -> None:
    model = _seeded_model()
    ids = torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.int64)
    out = model(ids)
    assert tuple(out.shape) == (2, 3, 64)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_block_preserves_the_residual_stream_shape() -> None:
    torch.manual_seed(1)
    block = Qwen3Block(_tiny_cfg())
    x = torch.randn(2, 5, 16)
    out = block(x)
    assert tuple(out.shape) == (2, 5, 16)
    assert not torch.allclose(out, x)


def test_attention_is_causal() -> None:
    model = _seeded_model()
    model.eval()
    ids = torch.tensor([[1, 4, 2, 7, 3]])
    changed = ids.clone()
    changed[:, -1] = 9
    with torch.no_grad():
        original = model(ids)
        altered = model(changed)
    assert torch.allclose(original[:, :-1], altered[:, :-1], atol=1e-6)
    assert not torch.allclose(original[:, -1], altered[:, -1], atol=1e-6)


def test_eval_mode_is_deterministic() -> None:
    model = _seeded_model()
    model.eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        first = model(ids)
        second = model(ids)
    assert torch.equal(first, second)


def test_kv_cache_matches_a_full_forward_pass() -> None:
    model = _seeded_model()
    model.eval()
    ids = torch.tensor([[1, 5, 2, 6, 3, 4]])
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        full = model(ids)
        prefill = model(ids[:, :4], kv_cache=cache)
        step = model(ids[:, 4:5], start_pos=4, kv_cache=cache)
    assert torch.allclose(prefill, full[:, :4], atol=1e-5)
    assert torch.allclose(step, full[:, 4:5], atol=1e-5)
    keys, values = cache[0]
    assert tuple(keys.shape) == (1, 2, 5, 4)
    assert tuple(values.shape) == (1, 2, 5, 4)


def test_start_pos_matches_explicit_position_ids() -> None:
    model = _seeded_model()
    model.eval()
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        at_zero = model(ids)
        shifted = model(ids, start_pos=3)
        explicit = model(ids, position_ids=torch.arange(3, 6))
        uneven = model(ids, position_ids=torch.tensor([[0, 1, 5]]))
    # Rotating every position by the same offset leaves all relative offsets
    # unchanged, so the causal attention weights and the logits do not move.
    assert torch.allclose(at_zero, shifted, atol=1e-6)
    assert torch.equal(shifted, explicit)
    assert not torch.allclose(at_zero, uneven)


def test_tie_embeddings_shares_one_parameter_and_saves_vocab_width() -> None:
    untied = _seeded_model()
    tied = _seeded_model(tie_embeddings=True)
    assert untied.out_head.weight is not untied.tok_emb.weight
    assert tied.out_head.weight is tied.tok_emb.weight
    assert count_parameters(tied) == count_parameters(untied) - 64 * 16
    # named_parameters() de-duplicates a shared tensor, so the head has no entry.
    names = dict(tied.named_parameters())
    assert "out_head.weight" not in names
    assert names["tok_emb.weight"] is tied.out_head.weight


def test_count_parameters_counts_the_shared_table_once() -> None:
    untied = _seeded_model()
    tied = _seeded_model(tie_embeddings=True)
    table = untied.tok_emb.weight.numel()
    assert count_parameters(untied) == count_parameters(untied.trf_blocks) + 2 * table + 16
    assert count_parameters(tied) == count_parameters(untied) - table
    assert count_parameters(tied, trainable_only=True) == count_parameters(tied)


def test_count_parameters_trainable_only_skips_frozen_parameters() -> None:
    model = _seeded_model()
    total = count_parameters(model)
    for parameter in model.trf_blocks[0].parameters():
        parameter.requires_grad_(False)
    frozen = sum(p.numel() for p in model.trf_blocks[0].parameters())
    assert count_parameters(model) == total
    assert count_parameters(model, trainable_only=True) == total - frozen


def test_optional_hidden_dim_sets_the_swiglu_width() -> None:
    default = _seeded_model(hidden_dim=None)
    explicit = _seeded_model(hidden_dim=48)
    default_ff = [module for module in default.trf_blocks[0].ff.parameters()]
    explicit_ff = [module for module in explicit.trf_blocks[0].ff.parameters()]
    assert sum(p.numel() for p in default_ff) == 3 * 16 * round(8 * 16 / 3)
    assert sum(p.numel() for p in explicit_ff) == 3 * 16 * 48


def test_gradients_reach_every_parameter() -> None:
    model = _seeded_model()
    ids = torch.tensor([[1, 2, 3]])
    model(ids).pow(2).mean().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("vocab_size", 0),
        ("context_length", -1),
        ("emb_dim", 0),
        ("n_heads", 0),
        ("n_kv_heads", 0),
        ("head_dim", 0),
        ("n_layers", 0),
        ("drop_rate", 1.0),
        ("hidden_dim", 0),
    ],
)
def test_invalid_configuration_raises_value_error(key: str, value: object) -> None:
    with pytest.raises(ValueError):
        Qwen3Model(_tiny_cfg(**{key: value}))


def test_missing_key_raises_value_error_naming_it() -> None:
    cfg = _tiny_cfg()
    del cfg["head_dim"]
    with pytest.raises(ValueError, match="head_dim"):
        Qwen3Model(cfg)


def test_non_divisible_kv_heads_raise_value_error() -> None:
    with pytest.raises(ValueError):
        Qwen3Model(_tiny_cfg(n_heads=4, n_kv_heads=3))


def test_sequence_past_the_context_window_raises_value_error() -> None:
    model = _seeded_model()
    with pytest.raises(ValueError, match="context_length"):
        model(torch.zeros(1, 17, dtype=torch.int64))
    with pytest.raises(ValueError):
        model(torch.zeros(1, 2, dtype=torch.int64), start_pos=15)


def test_bad_token_id_raises_value_error() -> None:
    model = _seeded_model()
    with pytest.raises(ValueError, match="token ids"):
        model(torch.tensor([[64]], dtype=torch.int64))
    with pytest.raises(ValueError):
        model(torch.tensor([[-1]], dtype=torch.int64))


def test_non_2d_input_raises_value_error() -> None:
    model = _seeded_model()
    with pytest.raises(ValueError):
        model(torch.tensor([1, 2, 3], dtype=torch.int64))
    with pytest.raises(ValueError):
        model(torch.tensor([[1.0, 2.0]]))


def test_empty_sequence_raises_value_error() -> None:
    model = _seeded_model()
    with pytest.raises(ValueError):
        model(torch.zeros(1, 0, dtype=torch.int64))


def test_state_dict_round_trip_reproduces_logits() -> None:
    torch.manual_seed(2)
    original = Qwen3Model(_tiny_cfg())
    torch.manual_seed(3)
    restored = Qwen3Model(_tiny_cfg())
    report = restored.load_state_dict(original.state_dict())
    assert report.missing_keys == []
    assert report.unexpected_keys == []
    ids = torch.tensor([[1, 2, 3, 4]])
    original.eval()
    restored.eval()
    with torch.no_grad():
        assert torch.equal(original(ids), restored(ids))


def test_left_padding_attention_mask_matches_unpadded_forward() -> None:
    model = _seeded_model()
    model.eval()
    short = torch.tensor([[7, 3, 9]], dtype=torch.int64)
    padded = torch.tensor([[0, 0, 7, 3, 9], [1, 2, 3, 4, 5]], dtype=torch.int64)
    mask = torch.tensor(
        [[False, False, True, True, True], [True, True, True, True, True]],
        dtype=torch.bool,
    )
    with torch.no_grad():
        unpadded_out = model(short)
        padded_out = model(padded, attention_mask=mask)
    assert torch.isfinite(padded_out).all()
    assert torch.allclose(padded_out[0, 2:], unpadded_out[0], atol=1e-5)


def test_left_padding_attention_mask_works_with_kv_cache_and_grads() -> None:
    model = _seeded_model()
    model.eval()
    short = torch.tensor([[7, 3, 9, 4]], dtype=torch.int64)
    prefill_ids = torch.tensor([[0, 0, 7, 3, 9]], dtype=torch.int64)
    prefill_mask = torch.tensor([[False, False, True, True, True]], dtype=torch.bool)
    step_ids = torch.tensor([[4]], dtype=torch.int64)
    step_mask = torch.tensor([[False, False, True, True, True, True]], dtype=torch.bool)
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        full = model(short)
        prefill_out = model(prefill_ids, kv_cache=cache, attention_mask=prefill_mask)
        step_out = model(step_ids, kv_cache=cache, attention_mask=step_mask)
    assert torch.allclose(prefill_out[0, 2:], full[0, :3], atol=1e-5)
    assert torch.allclose(step_out[0], full[0, 3:], atol=1e-5)

    # All-pad row must stay finite in both forward and backward.
    model.train()
    all_pad_mask = torch.zeros((1, 4), dtype=torch.bool)
    loss = model(torch.zeros((1, 4), dtype=torch.int64), attention_mask=all_pad_mask).sum()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_bad_attention_mask_raises_value_error() -> None:
    model = _seeded_model()
    ids = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    with pytest.raises(ValueError, match="dtype"):
        model(ids, attention_mask=torch.ones((1, 3), dtype=torch.int64))
    with pytest.raises(ValueError, match="shape"):
        model(ids, attention_mask=torch.ones((2, 3), dtype=torch.bool))
