"""CPU smoke test for ``from_scratch_lib.book2.distill`` (M9.8)."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from from_scratch_lib.book2.distill import (
    distill_step,
    distillation_loss,
    teacher_completions,
)

VOCAB = 7


class TinyLM(nn.Module):
    """A deterministic stand-in language model: ``(B, T)`` ids -> ``(B, T, V)`` logits."""

    def __init__(self, vocab_size: int = VOCAB, hidden: int = 4, seed: int = 11) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, hidden)
        self.head = nn.Linear(hidden, vocab_size)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, hidden, generator=generator))
            self.head.weight.copy_(0.5 * torch.randn(vocab_size, hidden, generator=generator))
            self.head.bias.copy_(0.1 * torch.randn(vocab_size, generator=generator))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.emb(input_ids))


class FixedLogitLM(nn.Module):
    """A teacher whose next-token logits are a fixed vector, one per position."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("fixed", logits)
        self.context_length = 4

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, length = input_ids.shape
        return self.fixed.to(input_ids.device).view(1, 1, -1).expand(batch, length, -1)


class CharTokenizer:
    """A tokenizer with the tiny surface ``teacher_completions`` needs."""

    def __init__(self, vocab: list[str], eos_token_id: int | None = None) -> None:
        self.vocab = vocab
        self.stoi = {token: index for index, token in enumerate(vocab)}
        self.eos_token_id = eos_token_id

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(char, 0) for char in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[int(index)] for index in ids)


@pytest.fixture()
def logits() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(3)
    student = torch.randn(2, 4, VOCAB, generator=generator, requires_grad=True)
    teacher = torch.randn(2, 4, VOCAB, generator=generator)
    labels = torch.tensor([[-100, -100, 3, 5], [-100, 1, 2, 0]], dtype=torch.long)
    return student, teacher, labels


@pytest.fixture()
def models() -> tuple[TinyLM, TinyLM]:
    return TinyLM(seed=11), TinyLM(seed=23)


def manual_kl(student: torch.Tensor, teacher: torch.Tensor, labels: torch.Tensor, temp: float) -> torch.Tensor:
    """Reference soft loss: forward KL over supervised rows, times ``temp ** 2``."""
    mask = labels.ne(-100)
    log_probs = torch.log_softmax(student[mask] / temp, dim=-1)
    probs = torch.softmax(teacher[mask] / temp, dim=-1)
    return (probs * (probs.log() - log_probs)).sum(dim=-1).mean() * temp**2


# --------------------------------------------------------------------------- loss


def test_distillation_loss_alpha_one_is_plain_cross_entropy(logits) -> None:
    student, teacher, labels = logits
    expected = F.cross_entropy(
        student.reshape(-1, VOCAB), labels.reshape(-1), ignore_index=-100
    )
    actual = distillation_loss(student, teacher, labels, alpha=1.0)
    assert actual.shape == ()
    assert torch.allclose(actual, expected, atol=1e-6)


def test_distillation_loss_alpha_zero_is_scaled_kl(logits) -> None:
    student, teacher, labels = logits
    actual = distillation_loss(student, teacher, labels, temperature=2.0, alpha=0.0)
    expected = manual_kl(student, teacher, labels, 2.0)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_distillation_loss_half_and_half_is_the_midpoint(logits) -> None:
    student, teacher, labels = logits
    hard = distillation_loss(student, teacher, labels, alpha=1.0)
    soft = distillation_loss(student, teacher, labels, alpha=0.0)
    mixed = distillation_loss(student, teacher, labels, alpha=0.5)
    assert torch.allclose(mixed, 0.5 * hard + 0.5 * soft, atol=1e-6)


def test_distillation_loss_temperature_flattens_the_soft_term(logits) -> None:
    student, teacher, labels = logits
    cold = distillation_loss(student, teacher, labels, temperature=1.0, alpha=0.0)
    warm = distillation_loss(student, teacher, labels, temperature=3.0, alpha=0.0)
    assert torch.allclose(cold, manual_kl(student, teacher, labels, 1.0), atol=1e-6)
    assert torch.allclose(warm, manual_kl(student, teacher, labels, 3.0), atol=1e-6)
    assert not torch.allclose(cold, warm)


def test_distillation_loss_is_zero_when_student_matches_teacher() -> None:
    logits = torch.randn(1, 3, VOCAB, generator=torch.Generator().manual_seed(5))
    labels = torch.tensor([[-100, 2, 4]], dtype=torch.long)
    loss = distillation_loss(logits, logits.clone(), labels, temperature=2.0, alpha=0.0)
    assert abs(float(loss)) < 1e-6


def test_distillation_loss_ignores_prompt_positions(logits) -> None:
    student, teacher, labels = logits
    masked = distillation_loss(student, teacher, labels, alpha=0.5)
    # Changing the logits of a masked position cannot change the loss.
    changed = student.detach().clone()
    changed[0, 0] = 1000.0
    teacher_changed = teacher.clone()
    teacher_changed[0, 0] = -1000.0
    assert torch.allclose(masked, distillation_loss(changed, teacher_changed, labels, alpha=0.5))


def test_distillation_loss_backpropagates_to_the_student_only(logits) -> None:
    student, teacher, labels = logits
    teacher = teacher.clone().requires_grad_(True)
    loss = distillation_loss(student, teacher, labels)
    loss.backward()
    assert student.grad is not None and not bool(torch.isnan(student.grad).any())
    assert teacher.grad is None


def test_distillation_loss_does_not_propagate_from_a_trainable_teacher() -> None:
    teacher_model = TinyLM(seed=41)
    student_model = TinyLM(seed=42)
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "labels": torch.tensor([[-100, -100, 2, 5]]),
    }
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=1e-3, weight_decay=0.0)
    distill_step(student_model, teacher_model, batch, optimizer)
    assert all(parameter.grad is None for parameter in teacher_model.parameters())


def test_distillation_loss_rejects_bad_shapes(logits) -> None:
    student, teacher, labels = logits
    with pytest.raises(ValueError, match=r"student_logits must have shape"):
        distillation_loss(student[0], teacher, labels)
    with pytest.raises(ValueError, match="same \\(B, T, V\\) shape"):
        distillation_loss(student, teacher[:, :3], labels)
    with pytest.raises(ValueError, match=r"labels must have shape \(B, T\)"):
        distillation_loss(student, teacher, labels[0])


def test_distillation_loss_rejects_bad_labels(logits) -> None:
    student, teacher, _ = logits
    with pytest.raises(ValueError, match="integer token ids"):
        distillation_loss(student, teacher, torch.zeros(2, 4))
    with pytest.raises(ValueError, match="at least one position"):
        distillation_loss(student, teacher, torch.full((2, 4), -100, dtype=torch.long))
    with pytest.raises(ValueError, match=r"labels must match the logits' \(B, T\) prefix"):
        distillation_loss(student, teacher, torch.tensor([[-100, 1, 2]], dtype=torch.long))


def test_distillation_loss_rejects_bad_hyperparameters(logits) -> None:
    student, teacher, labels = logits
    with pytest.raises(ValueError, match="temperature must be a positive"):
        distillation_loss(student, teacher, labels, temperature=0.0)
    with pytest.raises(ValueError, match="temperature must be a positive"):
        distillation_loss(student, teacher, labels, temperature=-1.0)
    with pytest.raises(ValueError, match="alpha must be in"):
        distillation_loss(student, teacher, labels, alpha=1.5)
    with pytest.raises(ValueError, match="alpha must be in"):
        distillation_loss(student, teacher, labels, alpha=-0.1)


def test_distillation_loss_accepts_list_labels(logits) -> None:
    student, teacher, _ = logits
    from_list = distillation_loss(student, teacher, [[-100, -100, 3, 5], [-100, 1, 2, 0]])
    from_tensor = distillation_loss(student, teacher, torch.tensor([[-100, -100, 3, 5], [-100, 1, 2, 0]]))
    assert torch.allclose(from_list, from_tensor)


# ------------------------------------------------------------------ teacher data


def test_teacher_completions_generates_greedy_tokens() -> None:
    # Position-independent logits: token 2 is always the arg-max, and there is no eos.
    logits = torch.tensor([[0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]])
    teacher = FixedLogitLM(logits)
    tokenizer = CharTokenizer(list("abcdefg"))
    results = teacher_completions(teacher, tokenizer, ["ab"], max_new_tokens=3)
    assert len(results) == 1
    assert results[0]["problem"] == "ab"
    assert results[0]["prompt_ids"] == [0, 1]
    assert results[0]["completion_ids"] == [2, 2, 2]
    assert results[0]["completion"] == "ccc"


def test_teacher_completions_stops_at_eos() -> None:
    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]])
    teacher = FixedLogitLM(logits)
    tokenizer = CharTokenizer(list("abcdefg"), eos_token_id=6)
    results = teacher_completions(teacher, tokenizer, ["ab"], max_new_tokens=4)
    assert results[0]["completion_ids"] == []
    assert results[0]["completion"] == ""


def test_teacher_completions_reads_the_problem_key() -> None:
    logits = torch.tensor([[5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    teacher = FixedLogitLM(logits)
    tokenizer = CharTokenizer(list("abcdefg"))
    results = teacher_completions(
        teacher, tokenizer, [{"problem": "ab", "gtruth_answer": "4"}], max_new_tokens=2
    )
    assert results[0]["problem"] == "ab"
    assert results[0]["completion_ids"] == [0, 0]


def test_teacher_completions_restores_training_mode() -> None:
    logits = torch.tensor([[0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]])
    teacher = FixedLogitLM(logits)
    teacher.train()
    teacher_completions(teacher, CharTokenizer(list("abcdefg")), ["a"], max_new_tokens=2)
    assert teacher.training is True


def test_teacher_completions_respects_the_context_window() -> None:
    logits = torch.tensor([[0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]])
    teacher = FixedLogitLM(logits)  # context_length = 4
    tokenizer = CharTokenizer(list("abcdefg"))
    results = teacher_completions(teacher, tokenizer, ["abcdef"], max_new_tokens=6)
    assert results[0]["completion_ids"] == [2] * 6


def test_teacher_completions_rejects_bad_arguments() -> None:
    teacher = FixedLogitLM(torch.zeros(1, VOCAB))
    tokenizer = CharTokenizer(list("abcdefg"))
    with pytest.raises(ValueError, match="max_new_tokens must be a positive"):
        teacher_completions(teacher, tokenizer, ["a"], max_new_tokens=0)
    with pytest.raises(ValueError, match="teacher must return"):
        teacher_completions(lambda ids: torch.zeros(ids.shape), tokenizer, ["a"], max_new_tokens=1)


# ----------------------------------------------------------------------- a step


def test_distill_step_reports_losses_and_moves_the_student(models) -> None:
    student, teacher = models
    before = copy.deepcopy(student.state_dict())
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [0, 4, 2, 1]]),
        "labels": torch.tensor([[-100, -100, 3, 5], [-100, 1, 2, 0]]),
    }
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.05, weight_decay=0.0)
    metrics = distill_step(student, teacher, batch, optimizer, temperature=2.0, alpha=0.5)
    assert set(metrics) == {"loss", "ce_loss", "kl_loss", "grad_norm"}
    assert isinstance(metrics["loss"], float) and metrics["loss"] > 0.0
    assert isinstance(metrics["ce_loss"], float)
    assert isinstance(metrics["kl_loss"], float)
    assert metrics["grad_norm"] >= 0.0
    assert not all(
        torch.equal(before[name], value) for name, value in student.state_dict().items()
    )


def test_distill_step_reports_none_for_a_disabled_term(models) -> None:
    student, teacher = models
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": torch.tensor([[-100, -100, 3, 5]])}
    hard_metrics = distill_step(
        student,
        teacher,
        batch,
        torch.optim.AdamW(student.parameters(), lr=0.01, weight_decay=0.0),
        alpha=1.0,
    )
    assert hard_metrics["kl_loss"] is None and hard_metrics["ce_loss"] is not None
    soft_metrics = distill_step(
        student,
        teacher,
        batch,
        torch.optim.AdamW(student.parameters(), lr=0.01, weight_decay=0.0),
        alpha=0.0,
    )
    assert soft_metrics["ce_loss"] is None and soft_metrics["kl_loss"] is not None


def test_distill_step_reduces_the_loss_it_reports(models) -> None:
    student, teacher = models
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": torch.tensor([[-100, -100, 3, 5]])}
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.05, weight_decay=0.0)
    losses = [distill_step(student, teacher, batch, optimizer)["loss"] for _ in range(30)]
    assert losses[-1] < losses[0]


def test_distill_step_is_deterministic_on_a_fixed_batch() -> None:
    torch.manual_seed(7)
    first, teacher = TinyLM(seed=11), TinyLM(seed=23)
    torch.manual_seed(7)
    second = TinyLM(seed=11)
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": torch.tensor([[-100, -100, 3, 5]])}
    first_metrics = distill_step(
        first, teacher, batch, torch.optim.AdamW(first.parameters(), lr=0.02, weight_decay=0.0)
    )
    second_metrics = distill_step(
        second, teacher, batch, torch.optim.AdamW(second.parameters(), lr=0.02, weight_decay=0.0)
    )
    assert first_metrics["loss"] == pytest.approx(second_metrics["loss"], rel=0, abs=0)
    for name, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[name])


def test_distill_step_rejects_bad_batches(models) -> None:
    student, teacher = models
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.01, weight_decay=0.0)
    with pytest.raises(ValueError, match="batch must be a mapping"):
        distill_step(student, teacher, {"input_ids": torch.tensor([[1]])}, optimizer)
    with pytest.raises(ValueError, match="input_ids must have shape"):
        distill_step(
            student,
            teacher,
            {"input_ids": torch.tensor([1, 2]), "labels": torch.tensor([-100, 3])},
            optimizer,
        )
    with pytest.raises(ValueError, match="integer token ids"):
        distill_step(
            student,
            teacher,
            {"input_ids": torch.tensor([[1.0, 2.0]]), "labels": torch.tensor([[-100, 3]])},
            optimizer,
        )
    with pytest.raises(ValueError, match="same shape as input_ids"):
        distill_step(
            student,
            teacher,
            {"input_ids": torch.tensor([[1, 2, 3]]), "labels": torch.tensor([[-100, 3]])},
            optimizer,
        )
