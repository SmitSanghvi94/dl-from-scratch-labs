"""CPU smoke test for ``from_scratch_lib.book2.scoring`` (M9.5)."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from from_scratch_lib.book2.scoring import (
    score_completion,
    sequence_entropy,
    sequence_logprob,
    token_logprobs,
)

VOCAB_SIZE = 11
HIDDEN = 6


class TinyLM(nn.Module):
    """A deterministic stand-in language model: ``(B, T)`` ids -> ``(B, T, V)`` logits."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, hidden: int = HIDDEN, seed: int = 7) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, hidden)
        self.head = nn.Linear(hidden, vocab_size)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, hidden, generator=generator))
            self.head.weight.copy_(0.4 * torch.randn(vocab_size, hidden, generator=generator))
            self.head.bias.copy_(0.1 * torch.randn(vocab_size, generator=generator))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.emb(input_ids))


def manual_logprobs(model: TinyLM, ids: torch.Tensor) -> torch.Tensor:
    """Reference computation: log_softmax then fancy indexing, no gather."""
    logits = model(ids)
    log_probs = torch.log_softmax(logits, dim=-1)
    rows = torch.arange(ids.shape[0], device=ids.device)[:, None]
    cols = torch.arange(ids.shape[1] - 1, device=ids.device)[None, :]
    return log_probs[rows, cols, ids[:, 1:]]


@pytest.fixture()
def model() -> TinyLM:
    return TinyLM().eval()


@pytest.fixture()
def ids() -> torch.Tensor:
    return torch.tensor([[1, 4, 2, 7, 3], [5, 5, 1, 9, 0]], dtype=torch.long)


def test_token_logprobs_shape_and_values(model: TinyLM, ids: torch.Tensor) -> None:
    scores = token_logprobs(model, ids)
    assert scores.shape == (2, 4)
    assert scores.dtype == torch.float32
    assert torch.allclose(scores, manual_logprobs(model, ids), atol=1e-6)
    assert bool((scores <= 0).all())


def test_token_logprobs_accepts_lists(model: TinyLM) -> None:
    from_list = token_logprobs(model, [[1, 2, 3]])
    from_tensor = token_logprobs(model, torch.tensor([[1, 2, 3]]))
    assert torch.allclose(from_list, from_tensor)


def test_token_logprobs_batch_rows_are_independent(model: TinyLM, ids: torch.Tensor) -> None:
    batched = token_logprobs(model, ids)
    for row in range(ids.shape[0]):
        alone = token_logprobs(model, ids[row : row + 1])
        assert torch.allclose(batched[row], alone[0], atol=1e-6)


def test_token_logprobs_rejects_bad_ids(model: TinyLM) -> None:
    with pytest.raises(ValueError, match=r"shape \(B, T\)"):
        token_logprobs(model, torch.tensor([1, 2, 3]))
    with pytest.raises(ValueError, match="at least two positions"):
        token_logprobs(model, torch.tensor([[1]]))
    with pytest.raises(ValueError, match="integer token ids"):
        token_logprobs(model, torch.tensor([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="needs at least two positions"):
        token_logprobs(model, torch.zeros(2, 1, dtype=torch.long))


def test_token_logprobs_rejects_out_of_range_id(model: TinyLM) -> None:
    with pytest.raises(ValueError, match="cannot embed token id"):
        token_logprobs(model, torch.tensor([[1, VOCAB_SIZE]]))


def test_token_logprobs_rejects_wrong_logits_shape() -> None:
    class FlatModel(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return torch.zeros(*input_ids.shape)

    with pytest.raises(ValueError, match=r"shape \(B, T, V\)"):
        token_logprobs(FlatModel(), torch.tensor([[1, 2, 3]]))


def test_token_logprobs_rejects_logits_narrower_than_the_ids() -> None:
    class NarrowModel(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return torch.zeros(input_ids.shape[0], input_ids.shape[1], 3)

    with pytest.raises(ValueError, match="outside the model vocabulary"):
        token_logprobs(NarrowModel(), torch.tensor([[1, 2, 5]]))


def test_token_logprobs_is_deterministic_and_detached(model: TinyLM, ids: torch.Tensor) -> None:
    first = token_logprobs(model, ids)
    second = token_logprobs(model, ids)
    assert torch.equal(first, second)
    assert not first.requires_grad


def test_sequence_logprob_matches_the_sliced_sum(model: TinyLM, ids: torch.Tensor) -> None:
    prompt, completion = ids[0, :2], ids[0, 2:]
    expected = token_logprobs(model, ids[0:1])[0, prompt.numel() - 1 :].sum()
    scored = sequence_logprob(model, prompt, completion)
    assert scored.shape == ()
    assert torch.allclose(scored, expected, atol=1e-6)


def test_sequence_logprob_equals_log_of_the_product(model: TinyLM, ids: torch.Tensor) -> None:
    prompt, completion = ids[1, :3], ids[1, 3:]
    per_token = token_logprobs(model, ids[1:2])[0, prompt.numel() - 1 :]
    assert torch.allclose(sequence_logprob(model, prompt, completion), per_token.sum(), atol=1e-6)
    product = torch.exp(per_token).prod()
    assert torch.allclose(torch.exp(sequence_logprob(model, prompt, completion)), product, atol=1e-6)


def test_sequence_logprob_rejects_bad_inputs(model: TinyLM) -> None:
    with pytest.raises(ValueError, match="prompt_ids must have shape"):
        sequence_logprob(model, torch.tensor([[1, 2]]), torch.tensor([3]))
    with pytest.raises(ValueError, match="completion_ids must contain at least one"):
        sequence_logprob(model, torch.tensor([1]), torch.tensor([], dtype=torch.long))
    with pytest.raises(ValueError, match="completion_ids must hold integer"):
        sequence_logprob(model, torch.tensor([1]), torch.tensor([1.5]))


def test_sequence_entropy_of_uniform_logits_is_log_vocab() -> None:
    entropy = sequence_entropy(torch.zeros(3, 11))
    assert entropy.shape == (3,)
    assert torch.allclose(entropy, torch.full((3,), math.log(11)), atol=1e-6)


def test_sequence_entropy_matches_the_textbook_formula() -> None:
    logits = torch.tensor([[0.0, 1.0, -1.0], [2.0, 2.0, 2.0]])
    probs = torch.softmax(logits, dim=-1)
    expected = -(probs * torch.log(probs)).sum(dim=-1)
    assert torch.allclose(sequence_entropy(logits), expected, atol=1e-6)
    assert sequence_entropy(logits)[1] == pytest.approx(math.log(3))


def test_sequence_entropy_is_shift_invariant() -> None:
    logits = torch.tensor([[0.3, -0.2, 1.4, 0.0]])
    shifted = logits + 5.0
    assert torch.allclose(sequence_entropy(logits), sequence_entropy(shifted), atol=1e-6)


def test_sequence_entropy_rejects_three_dimensional_logits() -> None:
    with pytest.raises(ValueError, match=r"shape \(B, V\)"):
        sequence_entropy(torch.zeros(2, 3, 4))


def test_sequence_entropy_is_differentiable() -> None:
    logits = torch.zeros(2, 5, requires_grad=True)
    sequence_entropy(logits).sum().backward()
    assert logits.grad is not None
    assert not bool(torch.isnan(logits.grad).any())


def test_score_completion_reports_consistent_numbers(model: TinyLM, ids: torch.Tensor) -> None:
    prompt, completion = ids[0, :2], ids[0, 2:]
    stats = score_completion(model, prompt, completion)
    assert set(stats) == {"logprob", "length", "perplexity"}
    assert isinstance(stats["logprob"], float)
    assert isinstance(stats["length"], int)
    assert isinstance(stats["perplexity"], float)
    assert stats["length"] == completion.numel()
    assert stats["logprob"] == pytest.approx(
        float(sequence_logprob(model, prompt, completion)), abs=1e-6
    )
    expected_perplexity = math.exp(-stats["logprob"] / stats["length"])
    assert stats["perplexity"] == pytest.approx(expected_perplexity, rel=1e-9)


def test_score_completion_accepts_device_keyword(model: TinyLM) -> None:
    prompt, completion = torch.tensor([1, 2]), torch.tensor([3, 4, 5])
    on_cpu = score_completion(model, prompt, completion, device="cpu")
    keyword = score_completion(model, prompt, completion, device=torch.device("cpu"))
    assert on_cpu == keyword


def test_score_completion_length_normalization_favours_short_high_confidence(
    model: TinyLM,
) -> None:
    prompt = torch.tensor([1, 2])
    short = score_completion(model, prompt, torch.tensor([3]))
    long = score_completion(model, prompt, torch.tensor([3, 4, 5, 6]))
    # The mean log probability is what the perplexity uses, so a longer completion is
    # only penalised if its extra tokens are individually less likely on average.
    assert short["perplexity"] == pytest.approx(math.exp(-short["logprob"]), rel=1e-9)
    assert long["perplexity"] == pytest.approx(math.exp(-long["logprob"] / 4), rel=1e-9)


def test_score_completion_rejects_empty_completion(model: TinyLM) -> None:
    with pytest.raises(ValueError, match="completion_ids must contain at least one"):
        score_completion(model, torch.tensor([1]), torch.tensor([], dtype=torch.long))
