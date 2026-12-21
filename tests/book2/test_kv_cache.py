"""CPU smoke test for ``from_scratch_lib.book2.kv_cache`` (M10.1)."""

from __future__ import annotations

import pytest
import torch

from from_scratch_lib.book2.kv_cache import KVCache


def _cache(**overrides: object) -> KVCache:
    """A tiny cache with the shape knobs this test cares about."""
    kwargs: dict[str, object] = {
        "n_layers": 2,
        "batch_size": 1,
        "num_kv_heads": 2,
        "max_seq_len": 8,
        "head_dim": 4,
    }
    kwargs.update(overrides)
    return KVCache(**kwargs)  # type: ignore[arg-type]


def _kv(batch: int, heads: int, seq: int, dim: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    k = torch.randn(batch, heads, seq, dim, generator=generator)
    v = torch.randn(batch, heads, seq, dim, generator=generator)
    return k, v


def test_construction_allocates_empty_buffers() -> None:
    cache = _cache()
    assert cache.keys.shape == (2, 1, 2, 8, 4)
    assert cache.values.shape == (2, 1, 2, 8, 4)
    assert cache.keys.dtype == torch.float32
    assert cache.keys.device.type == "cpu"
    assert cache.seq_len == 0
    assert torch.count_nonzero(cache.keys) == 0
    assert torch.count_nonzero(cache.values) == 0


def test_update_writes_slice_and_returns_filled_prefix() -> None:
    cache = _cache()
    k, v = _kv(1, 2, 3, 4)
    keys, values = cache.update(layer_idx=0, k=k, v=v, start_pos=0)

    assert keys.shape == (1, 2, 3, 4)
    assert values.shape == (1, 2, 3, 4)
    assert torch.equal(keys, k)
    assert torch.equal(values, v)
    assert cache.seq_len == 3

    k2, v2 = _kv(1, 2, 2, 4, seed=1)
    keys2, values2 = cache.update(layer_idx=0, k=k2, v=v2, start_pos=3)
    assert keys2.shape == (1, 2, 5, 4)
    assert torch.equal(keys2[:, :, :3], k)
    assert torch.equal(keys2[:, :, 3:], k2)
    assert torch.equal(values2[:, :, 3:], v2)
    assert cache.seq_len == 5
    # The tail of the allocation is untouched and still zero.
    assert torch.count_nonzero(cache.keys[:, :, :, 5:]) == 0


def test_returned_prefix_is_a_view_of_the_buffer() -> None:
    cache = _cache()
    k, v = _kv(1, 2, 2, 4)
    keys, values = cache.update(0, k, v, 0)
    assert keys.untyped_storage().data_ptr() == cache.keys.untyped_storage().data_ptr()
    assert values.untyped_storage().data_ptr() == cache.values.untyped_storage().data_ptr()

    # A later write into a disjoint slot must be visible through a fresh view,
    # and must not move the storage the first view points at.
    k2, v2 = _kv(1, 2, 1, 4, seed=2)
    cache.update(0, k2, v2, 2)
    assert cache.seq_len == 3
    assert torch.equal(cache.keys[0, :, :, 2], k2[:, :, 0])


def test_layers_do_not_overwrite_each_other() -> None:
    cache = _cache()
    k0, v0 = _kv(1, 2, 2, 4, seed=3)
    k1, v1 = _kv(1, 2, 2, 4, seed=4)
    cache.update(0, k0, v0, 0)
    keys1, values1 = cache.update(1, k1, v1, 0)
    assert torch.equal(keys1, k1)
    assert torch.equal(values1, v1)
    assert torch.equal(cache.keys[0, :, :, :2], k0)
    assert not torch.equal(k0, k1)


def test_batch_rows_are_independent() -> None:
    cache = _cache(batch_size=2)
    k = torch.zeros(2, 2, 1, 4)
    k[1] = 5.0
    v = torch.ones(2, 2, 1, 4)
    keys, _ = cache.update(0, k, v, 0)
    assert torch.equal(keys[0], torch.zeros(2, 1, 4))
    assert torch.equal(keys[1], torch.full((2, 1, 4), 5.0))


def test_reset_zeroes_buffers_and_restarts_positions() -> None:
    cache = _cache()
    k, v = _kv(1, 2, 4, 4)
    cache.update(0, k, v, 0)
    assert cache.seq_len == 4
    cache.reset()
    assert cache.seq_len == 0
    assert torch.count_nonzero(cache.keys) == 0
    assert torch.count_nonzero(cache.values) == 0
    # The same storage is reused, so decoding can restart without allocating.
    keys, _ = cache.update(0, k, v, 0)
    assert keys.shape == (1, 2, 4, 4)


def test_a_zero_length_update_is_a_no_op() -> None:
    cache = _cache()
    empty = torch.zeros(1, 2, 0, 4)
    keys, values = cache.update(0, empty, empty, 0)
    assert keys.shape == (1, 2, 0, 4)
    assert values.shape == (1, 2, 0, 4)
    assert cache.seq_len == 0


def test_bf16_cache_halves_bytes_and_casts_input() -> None:
    fp32 = _cache()
    bf16 = _cache(dtype=torch.bfloat16)
    assert bf16.keys.element_size() == 2
    assert fp32.keys.element_size() == 4
    # keys + values on both sides: the bf16 cache is exactly half the bytes.
    fp32_bytes = fp32.keys.numel() * fp32.keys.element_size() * 2
    bf16_bytes = bf16.keys.numel() * bf16.keys.element_size() * 2
    assert bf16_bytes * 2 == fp32_bytes
    k, v = _kv(1, 2, 2, 4, seed=5)
    keys, _ = bf16.update(0, k, v, 0)
    assert keys.dtype == torch.bfloat16
    assert keys.shape == (1, 2, 2, 4)
    assert torch.allclose(keys.float(), k, atol=0.02)


def test_overflow_raises_value_error_naming_the_numbers() -> None:
    cache = _cache(max_seq_len=4)
    k, v = _kv(1, 2, 2, 4)
    cache.update(0, k, v, 0)
    k2, v2 = _kv(1, 2, 3, 4, seed=6)
    with pytest.raises(ValueError, match="cache overflow"):
        cache.update(0, k2, v2, 2)
    # The failed call must not have advanced the counter.
    assert cache.seq_len == 2


def test_bad_arguments_raise_value_error() -> None:
    cache = _cache()
    k, v = _kv(1, 2, 2, 4)
    with pytest.raises(ValueError, match="layer_idx"):
        cache.update(2, k, v, 0)
    with pytest.raises(ValueError, match="layer_idx"):
        cache.update(-1, k, v, 0)
    with pytest.raises(ValueError, match="non-negative"):
        cache.update(0, k, v, -1)
    with pytest.raises(ValueError, match="batch, num_kv_heads"):
        cache.update(0, k[0], v[0], 0)
    with pytest.raises(ValueError, match="same shape"):
        cache.update(0, k, v[:, :, :1], 0)
    with pytest.raises(ValueError, match="num_kv_heads"):
        cache.update(0, k[:, :1], v[:, :1], 0)
    with pytest.raises(ValueError, match="head_dim"):
        cache.update(0, k[:, :, :, :2], v[:, :, :, :2], 0)
    with pytest.raises(ValueError, match="n_layers"):
        _cache(n_layers=0)
    with pytest.raises(ValueError, match="max_seq_len"):
        _cache(max_seq_len=0)
    with pytest.raises(ValueError, match="floating"):
        _cache(dtype=torch.int64)


def test_same_seed_same_buffers() -> None:
    first = _cache()
    second = _cache()
    k, v = _kv(1, 2, 3, 4, seed=7)
    first.update(0, k, v, 0)
    second.update(0, k, v, 0)
    assert torch.equal(first.keys, second.keys)
    assert torch.equal(first.values, second.values)


def test_gradient_input_is_stored_without_a_graph() -> None:
    cache = _cache()
    k = torch.randn(1, 2, 2, 4, requires_grad=True)
    v = torch.randn(1, 2, 2, 4)
    keys, _ = cache.update(0, k, v, 0)
    assert not keys.requires_grad
    assert cache.keys.grad_fn is None
