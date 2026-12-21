"""CPU smoke test for ``from_scratch_lib.book2.sampling`` (M9.4)."""

from __future__ import annotations

import math

import pytest
import torch

from from_scratch_lib.book2.sampling import (
    apply_temperature,
    sample_next_token,
    top_k_filter,
    top_p_filter,
)

SCORES = torch.tensor(
    [[-0.4, -2.6, 0.2, -1.4, 1.9, -0.8, -0.3, -2.2, 0.5, 1.3]],
    dtype=torch.float32,
)


def _probs(scores: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    return torch.softmax(apply_temperature(scores, temperature), dim=-1)


def _entropy(probs: torch.Tensor) -> float:
    return float(-(probs * torch.log(probs)).sum())


def test_apply_temperature_scales_without_mutating() -> None:
    before = SCORES.clone()
    warmed = apply_temperature(SCORES, 2.0)
    assert warmed.shape == SCORES.shape
    assert torch.equal(SCORES, before)
    assert torch.allclose(warmed, SCORES / 2.0)
    assert torch.allclose(apply_temperature(SCORES, 1.0), SCORES)


def test_apply_temperature_rejects_non_positive_values() -> None:
    for bad in (0.0, -1.0, 0):
        with pytest.raises(ValueError):
            apply_temperature(SCORES, bad)
    with pytest.raises(ValueError):
        apply_temperature(SCORES, True)
    with pytest.raises(ValueError):
        apply_temperature([[1.0, 2.0]], 1.0)  # type: ignore[arg-type]


def test_higher_temperature_flattens_the_distribution() -> None:
    entropies = [_entropy(_probs(SCORES, t)) for t in (0.5, 1.0, 2.0)]
    assert entropies[0] < entropies[1] < entropies[2]
    # Greedy choice does not depend on the temperature: argmax is scale invariant.
    assert [int(_probs(SCORES, t).argmax()) for t in (0.5, 1.0, 2.0)] == [4, 4, 4]


def test_top_p_filter_keeps_the_minimal_nucleus() -> None:
    probs = _probs(SCORES)
    filtered = top_p_filter(probs, 0.8)
    assert filtered.shape == probs.shape
    assert torch.allclose(filtered.sum(dim=-1), torch.ones(1))
    kept = filtered[0] > 0
    sorted_probs = torch.sort(probs, dim=-1, descending=True).values[0]
    n_kept = int(kept.sum())
    assert n_kept >= 1
    assert float(sorted_probs[:n_kept].sum()) >= 0.8
    assert float(sorted_probs[: n_kept - 1].sum()) < 0.8
    # Surviving tokens keep their renormalized mass (compared in sorted order).
    survivors = torch.sort(filtered[0], descending=True).values[:n_kept]
    assert torch.allclose(survivors, sorted_probs[:n_kept] / sorted_probs[:n_kept].sum())


def test_top_p_filter_always_keeps_at_least_one_token() -> None:
    probs = _probs(SCORES)
    tiny = top_p_filter(probs, 1e-9)
    assert int((tiny > 0).sum()) == 1
    assert int(tiny.argmax()) == 4  # the highest-probability token survives
    assert math.isclose(float(tiny.sum()), 1.0, rel_tol=1e-6)


def test_top_p_filter_boundaries_and_validation() -> None:
    probs = _probs(SCORES)
    before = probs.clone()
    assert torch.allclose(top_p_filter(probs, 1.0), probs, atol=1e-6)
    assert torch.equal(probs, before)  # input is never mutated
    for bad in (0.0, -0.5, 1.5, 2):
        with pytest.raises(ValueError):
            top_p_filter(probs, bad)
    with pytest.raises(ValueError):
        top_p_filter(probs, True)
    with pytest.raises(ValueError):
        top_p_filter(probs[0], 0.9)  # 1-D input is rejected
    with pytest.raises(ValueError):
        top_p_filter(probs.to(torch.int64), 0.9)
    with pytest.raises(ValueError):
        top_p_filter(probs - 1.0, 0.9)  # negative "probabilities"


def test_top_k_filter_keeps_exactly_k_tokens() -> None:
    probs = _probs(SCORES)
    before = probs.clone()
    filtered = top_k_filter(probs, 3)
    assert int((filtered[0] > 0).sum()) == 3
    assert torch.allclose(filtered.sum(dim=-1), torch.ones(1))
    assert torch.equal(probs, before)
    top_three = torch.sort(probs, dim=-1, descending=True).values[0, :3]
    assert torch.allclose(torch.sort(filtered[0], descending=True).values[:3], top_three / top_three.sum())


def test_top_k_filter_boundaries_and_validation() -> None:
    probs = _probs(SCORES)
    assert torch.allclose(top_k_filter(probs, probs.shape[-1]), probs, atol=1e-6)
    assert torch.allclose(top_k_filter(probs, 1).sum(dim=-1), torch.ones(1))
    for bad in (0, -1, 11):
        with pytest.raises(ValueError):
            top_k_filter(probs, bad)
    with pytest.raises(ValueError):
        top_k_filter(probs, True)


def test_sample_next_token_greedy_matches_argmax() -> None:
    tokens = sample_next_token(SCORES, temperature=0.0)
    assert tokens.shape == (1, 1)
    assert tokens.dtype == torch.int64
    assert int(tokens.item()) == int(SCORES.argmax())
    assert torch.equal(
        sample_next_token(SCORES, temperature=-1.0),
        sample_next_token(SCORES, temperature=0.0),
    )


def test_sample_next_token_is_reproducible_with_a_seed() -> None:
    batch = torch.cat([SCORES, SCORES.flip(-1)], dim=0)
    torch.manual_seed(11)
    first = sample_next_token(batch, temperature=0.9, top_p=0.9)
    torch.manual_seed(11)
    second = sample_next_token(batch, temperature=0.9, top_p=0.9)
    assert torch.equal(first, second)
    assert first.shape == (2, 1)
    assert first.dtype == torch.int64
    assert all(0 <= int(token) < batch.shape[-1] for token in first.flatten())


def test_sample_next_token_respects_the_filters() -> None:
    probs = _probs(SCORES)
    allowed = set(torch.nonzero(top_p_filter(probs, 0.5)[0]).flatten().tolist())
    torch.manual_seed(3)
    for _ in range(50):
        token = int(sample_next_token(SCORES, temperature=1.0, top_p=0.5).item())
        assert token in allowed
    top_k_allowed = set(torch.topk(probs[0], 2).indices.tolist())
    torch.manual_seed(3)
    for _ in range(50):
        token = int(sample_next_token(SCORES, temperature=1.0, top_k=2).item())
        assert token in top_k_allowed


def test_sample_next_token_propagates_filter_validation() -> None:
    with pytest.raises(ValueError):
        sample_next_token(SCORES, temperature=1.0, top_p=0.0)
    with pytest.raises(ValueError):
        sample_next_token(SCORES, temperature=1.0, top_k=0)
    with pytest.raises(ValueError):
        sample_next_token(SCORES[0], temperature=1.0)
    with pytest.raises(ValueError):
        sample_next_token(SCORES, temperature=None)  # type: ignore[arg-type]

