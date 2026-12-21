"""CPU smoke test for ``from_scratch_lib.book2.qwen3_layers`` (M6.5)."""

from __future__ import annotations

import math

import pytest
import torch

from from_scratch_lib.book2.qwen3_layers import (
    GroupedQueryAttention,
    RMSNorm,
    RotaryPositionalEmbedding,
    SwiGLU,
)


def test_rmsnorm_matches_manual_formula() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(dim=8)
    x = torch.randn(2, 3, 8)
    expected = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    assert torch.allclose(norm(x), expected, atol=1e-6)
    assert tuple(norm(x).shape) == (2, 3, 8)


def test_rmsnorm_output_rms_is_one_and_mean_is_not_forced_to_zero() -> None:
    torch.manual_seed(1)
    norm = RMSNorm(dim=16)
    x = torch.randn(4, 16) * 7 + 3
    out = norm(x)
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)
    assert not torch.allclose(out.mean(dim=-1), torch.zeros(4), atol=1e-3)


def test_rmsnorm_keeps_input_dtype_and_runs_in_float32() -> None:
    torch.manual_seed(2)
    norm = RMSNorm(dim=8)
    x = torch.randn(2, 8).to(torch.bfloat16)
    out = norm(x)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, norm(x.float()).to(torch.bfloat16))


def test_rmsnorm_has_one_scale_and_no_shift() -> None:
    norm = RMSNorm(dim=12)
    assert [name for name, _ in norm.named_parameters()] == ["scale"]
    assert norm.scale.numel() == 12
    assert torch.equal(norm.scale, torch.ones(12))
    assert [name for name, _ in norm.named_buffers()] == []


@pytest.mark.parametrize(("dim", "eps"), [(0, 1e-6), (-4, 1e-6), (8, 0.0), (8, -1e-6)])
def test_rmsnorm_rejects_invalid_configuration(dim: int, eps: float) -> None:
    with pytest.raises(ValueError):
        RMSNorm(dim=dim, eps=eps)


def test_rope_preserves_shape_dtype_and_length() -> None:
    torch.manual_seed(3)
    rope = RotaryPositionalEmbedding(head_dim=8, max_seq_len=32)
    x = torch.randn(2, 3, 10, 8)
    out = rope(x)
    assert tuple(out.shape) == (2, 3, 10, 8)
    assert out.dtype == x.dtype
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_zero_angle_leaves_a_pair_unchanged() -> None:
    rope = RotaryPositionalEmbedding(head_dim=2, max_seq_len=4, theta=1_000_000.0)
    # At position 0 the angle is zero, so the vector must come back unchanged.
    x = torch.tensor([[[[1.0, 0.5]]]])
    assert torch.allclose(rope(x), x, atol=1e-6)
    # The stored tables are the definition of the rotation; check one entry.
    assert torch.allclose(rope.cos_cached[0], torch.ones(2))
    assert torch.allclose(rope.sin_cached[0], torch.zeros(2))


def test_rope_start_pos_and_explicit_positions_agree() -> None:
    torch.manual_seed(4)
    rope = RotaryPositionalEmbedding(head_dim=8, max_seq_len=16)
    x = torch.randn(1, 2, 4, 8)
    assert torch.equal(rope(x, start_pos=5), rope(x, position_ids=torch.arange(5, 9)))

    batched = torch.arange(5, 9).unsqueeze(0)
    assert torch.equal(rope(x, position_ids=batched), rope(x, start_pos=5))


def test_rope_score_depends_only_on_the_relative_offset() -> None:
    torch.manual_seed(5)
    rope = RotaryPositionalEmbedding(head_dim=8, max_seq_len=8)
    query = torch.randn(1, 1, 1, 8).repeat(1, 1, 6, 1)
    key = torch.randn(1, 1, 1, 8).repeat(1, 1, 6, 1)
    scores = rope(query) @ rope(key).transpose(-2, -1)
    for offset in range(4):
        diagonal = scores[0, 0].diagonal(offset)
        assert torch.allclose(diagonal, diagonal.mean().expand_as(diagonal), atol=1e-5)


@pytest.mark.parametrize(
    ("head_dim", "max_seq_len", "theta"),
    [(7, 8, 1e6), (0, 8, 1e6), (8, -1, 1e6), (8, 8, 0.0)],
)
def test_rope_rejects_invalid_configuration(
    head_dim: int, max_seq_len: int, theta: float
) -> None:
    with pytest.raises(ValueError):
        RotaryPositionalEmbedding(head_dim=head_dim, max_seq_len=max_seq_len, theta=theta)


def test_rope_rejects_positions_past_the_table() -> None:
    rope = RotaryPositionalEmbedding(head_dim=8, max_seq_len=4)
    x = torch.randn(1, 1, 2, 8)
    with pytest.raises(ValueError):
        rope(x, start_pos=3)
    with pytest.raises(ValueError):
        rope(x, position_ids=torch.tensor([[0, 9]]))


def test_rope_has_no_persistent_state() -> None:
    rope = RotaryPositionalEmbedding(head_dim=8, max_seq_len=8)
    assert rope.state_dict() == {}


def test_swiglu_preserves_shape_and_uses_the_gate() -> None:
    torch.manual_seed(6)
    ff = SwiGLU(dim=16, hidden_dim=32)
    x = torch.randn(2, 5, 16)
    expected = torch.nn.functional.silu(ff.w_gate(x)) * ff.w_up(x)
    expected = ff.w_down(expected)
    ff.eval()
    assert torch.allclose(ff(x), expected, atol=1e-6)
    assert tuple(ff(x).shape) == (2, 5, 16)


def test_swiglu_default_hidden_width() -> None:
    assert SwiGLU(dim=32).hidden_dim == round(8 * 32 / 3)
    assert SwiGLU(dim=1024).hidden_dim == round(8 * 1024 / 3)
    assert SwiGLU(dim=32).w_gate.out_features == SwiGLU(dim=32).hidden_dim


def test_swiglu_parameter_count_and_no_biases() -> None:
    ff = SwiGLU(dim=16, hidden_dim=32)
    expected = 3 * 16 * 32
    assert sum(p.numel() for p in ff.parameters()) == expected
    assert all(module.bias is None for module in (ff.w_gate, ff.w_up, ff.w_down))


@pytest.mark.parametrize(("dim", "hidden"), [(0, 8), (-2, 8), (8, 0), (8, -1)])
def test_swiglu_rejects_invalid_widths(dim: int, hidden: int) -> None:
    with pytest.raises(ValueError):
        SwiGLU(dim=dim, hidden_dim=hidden)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, 2.0])
def test_swiglu_rejects_invalid_dropout(dropout: float) -> None:
    with pytest.raises(ValueError):
        SwiGLU(dim=8, dropout=dropout)


def _small_attention() -> GroupedQueryAttention:
    torch.manual_seed(7)
    return GroupedQueryAttention(
        d_model=32,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        max_seq_len=64,
    )


def test_gqa_output_shape_and_parameter_budget() -> None:
    attn = _small_attention()
    x = torch.randn(2, 6, 32)
    out = attn(x)
    assert tuple(out.shape) == (2, 6, 32)
    projections = sum(
        p.numel()
        for module in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
        for p in module.parameters()
    )
    assert projections == 2 * 32 * 32 + 2 * 32 * 16
    norms = sum(p.numel() for p in (attn.q_norm, attn.k_norm) for p in p.parameters())
    assert sum(p.numel() for p in attn.parameters()) == projections + norms
    assert attn.group_size == 2


def test_gqa_mask_hides_the_future() -> None:
    attn = _small_attention()
    attn.eval()
    x = torch.randn(1, 5, 32)
    changed = x.clone()
    changed[:, -1] += 10.0
    with torch.no_grad():
        original_out = attn(x)
        changed_out = attn(changed)
    assert torch.allclose(original_out[:, :-1], changed_out[:, :-1], atol=1e-6)
    assert not torch.allclose(original_out[:, -1], changed_out[:, -1], atol=1e-6)


def test_gqa_kv_cache_matches_full_forward() -> None:
    attn = _small_attention()
    attn.eval()
    x = torch.randn(1, 5, 32)
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        full = attn(x)
        prefill = attn(x[:, :4], start_pos=0, kv_cache=cache)
        step = attn(x[:, 4:5], start_pos=4, kv_cache=cache, layer_idx=0)
    assert torch.allclose(prefill, full[:, :4], atol=1e-5)
    assert torch.allclose(step, full[:, 4:5], atol=1e-5)
    cached_keys, cached_values = cache[0]
    assert tuple(cached_keys.shape) == (1, 2, 5, 8)
    assert tuple(cached_values.shape) == (1, 2, 5, 8)


def test_gqa_qk_norm_pins_the_per_head_rms() -> None:
    attn = _small_attention()
    x = torch.randn(2, 6, 32)
    queries = attn.q_proj(x).view(2, 6, 4, 8).transpose(1, 2)
    normalized = attn.q_norm(queries)
    rms = normalized.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)
    assert not torch.allclose(queries.pow(2).mean(dim=-1).sqrt(), torch.ones(2, 4, 6), atol=1e-3)


def test_gqa_without_qk_norm_has_no_norm_parameters() -> None:
    attn = GroupedQueryAttention(
        d_model=16,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        max_seq_len=8,
        qk_norm=False,
    )
    assert attn.q_norm is None
    assert attn.k_norm is None
    names = {name for name, _ in attn.named_parameters()}
    assert "q_norm.scale" not in names


def test_gqa_is_deterministic_in_eval_mode() -> None:
    attn = _small_attention()
    attn.eval()
    x = torch.randn(2, 4, 32)
    with torch.no_grad():
        first = attn(x)
        second = attn(x)
    assert torch.equal(first, second)


def test_gqa_gradients_reach_every_parameter() -> None:
    attn = GroupedQueryAttention(
        d_model=16, num_heads=4, num_kv_heads=2, head_dim=4, max_seq_len=8, dropout=0.0
    )
    x = torch.randn(2, 4, 16)
    attn(x).pow(2).mean().backward()
    assert all(p.grad is not None for p in attn.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in attn.parameters())


@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "head_dim", "d_model"),
    [
        (4, 3, 8, 32),
        (0, 1, 8, 32),
        (4, 0, 8, 32),
        (4, 2, 7, 32),
        (4, 2, 8, 0),
    ],
)
def test_gqa_rejects_invalid_configuration(
    num_heads: int, num_kv_heads: int, head_dim: int, d_model: int
) -> None:
    with pytest.raises(ValueError):
        GroupedQueryAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_seq_len=8,
        )


def test_gqa_rejects_sequences_longer_than_the_rope_table() -> None:
    attn = GroupedQueryAttention(
        d_model=16, num_heads=4, num_kv_heads=2, head_dim=4, max_seq_len=8
    )
    with pytest.raises(ValueError):
        attn(torch.randn(1, 9, 16))


def test_gqa_repeat_interleave_maps_heads_to_groups() -> None:
    torch.manual_seed(8)
    attn = GroupedQueryAttention(
        d_model=16, num_heads=4, num_kv_heads=2, head_dim=4, max_seq_len=8
    )
    keys = torch.randn(1, 2, 3, 4)
    expanded = keys.repeat_interleave(attn.group_size, dim=1)
    assert torch.equal(expanded[:, 0], keys[:, 0])
    assert torch.equal(expanded[:, 1], keys[:, 0])
    assert torch.equal(expanded[:, 2], keys[:, 1])
    assert torch.equal(expanded[:, 3], keys[:, 1])


def test_attention_math_matches_a_manual_reference() -> None:
    torch.manual_seed(9)
    attn = GroupedQueryAttention(
        d_model=8, num_heads=2, num_kv_heads=1, head_dim=4, max_seq_len=4, qk_norm=False
    )
    attn.eval()
    x = torch.randn(1, 3, 8)
    with torch.no_grad():
        queries = attn.q_proj(x).view(1, 3, 2, 4).transpose(1, 2)
        keys = attn.k_proj(x).view(1, 3, 1, 4).transpose(1, 2)
        values = attn.v_proj(x).view(1, 3, 1, 4).transpose(1, 2)
        queries = attn.rope(queries)
        keys = attn.rope(keys)
        keys = keys.repeat_interleave(attn.group_size, dim=1)
        values = values.repeat_interleave(attn.group_size, dim=1)
        scores = queries @ keys.transpose(2, 3) / math.sqrt(attn.head_dim)
        mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
        weights = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        context = (weights @ values).transpose(1, 2).contiguous().view(1, 3, 8)
        reference = attn.o_proj(context)
    assert torch.allclose(attn(x), reference, atol=1e-6)
