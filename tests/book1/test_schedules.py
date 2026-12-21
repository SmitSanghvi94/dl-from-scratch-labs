"""CPU smoke tests for :mod:`from_scratch_lib.book1.schedules`.

The module promises two contracts to the rest of the course.  ``WarmupCosineSchedule``
must hit its two endpoints *exactly* (``base_lr`` at the end of warmup, ``min_lr`` on
the final update), write the rate into every optimizer group, and refuse impossible
configurations.  ``train_with_schedule`` must return two equally long loss lists,
clip the gradient norm before the update, and be bit-for-bit repeatable on a fixed
seed.  Every test below is fast enough to run offline on CPU.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from from_scratch_lib.book1.schedules import WarmupCosineSchedule, train_with_schedule

BLOCK = 8
VOCAB = 11


class TinyLM(nn.Module):
    """A minimal next-token model: token embedding + position embedding + linear head."""

    def __init__(self, vocab_size: int = VOCAB, emb_dim: int = 8, block_size: int = BLOCK) -> None:
        super().__init__()
        self.token = nn.Embedding(vocab_size, emb_dim)
        self.position = nn.Embedding(block_size, emb_dim)
        self.head = nn.Linear(emb_dim, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        batch, steps = idx.shape
        positions = torch.arange(steps, device=idx.device)
        hidden = self.token(idx) + self.position(positions)
        return self.head(hidden)


def _make_optimizer(model: nn.Module, lr: float = 0.2) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)


def _make_loaders(
    seed: int = 7, batches: int = 2, batch_size: int = 3
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randint(0, VOCAB, (batches * batch_size, BLOCK), generator=generator)
    targets = torch.randint(0, VOCAB, (batches * batch_size, BLOCK), generator=generator)
    dataset = torch.utils.data.TensorDataset(inputs, targets)
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    val_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def _schedule(model: nn.Module, warmup: int = 3, total: int = 10, min_lr: float = 0.01):
    optimizer = _make_optimizer(model)
    scheduler = WarmupCosineSchedule(
        optimizer, warmup_steps=warmup, total_steps=total, min_lr=min_lr
    )
    return optimizer, scheduler


# ---------------------------------------------------------------------------
# WarmupCosineSchedule
# ---------------------------------------------------------------------------
def test_warmup_is_linear_and_reaches_the_peak_exactly() -> None:
    model = TinyLM()
    optimizer, scheduler = _schedule(model, warmup=4, total=12, min_lr=0.01)
    base_lr = 0.2
    seen = [scheduler.step() for _ in range(4)]
    assert seen == pytest.approx(
        [base_lr * (step + 1) / 4 for step in range(4)], rel=0, abs=1e-15
    )
    # Update 3 is the last warmup update, so it carries the peak rate bit-for-bit.
    assert seen[-1] == base_lr
    assert scheduler.get_last_lr() == [base_lr]


def test_the_handover_from_warmup_to_cosine_is_smooth() -> None:
    model = TinyLM()
    _, scheduler = _schedule(model, warmup=5, total=20, min_lr=0.0)
    rates = [scheduler.step() for _ in range(20)]
    assert rates[4] == pytest.approx(0.2, abs=1e-15)
    assert rates[5] == pytest.approx(0.2, abs=1e-15)
    # After the peak the rate never increases again.
    assert all(later <= earlier + 1e-15 for earlier, later in zip(rates[5:], rates[6:], strict=False))


def test_cosine_decay_reaches_min_lr_on_the_final_update() -> None:
    model = TinyLM()
    _, scheduler = _schedule(model, warmup=3, total=10, min_lr=0.01)
    rates = [scheduler.step() for _ in range(10)]
    assert rates[-1] == pytest.approx(0.01, abs=1e-15)
    assert rates[3] == pytest.approx(0.2, abs=1e-15)
    # A half cosine is symmetric around its midpoint, which falls at half the
    # decay span: decay updates are 3..9, so 6 is the midpoint.
    midpoint = 0.01 + (0.2 - 0.01) * 0.5 * (1.0 + math.cos(math.pi * 0.5))
    assert rates[6] == pytest.approx(midpoint, abs=1e-15)


def test_the_rate_never_leaves_the_band_and_steps_past_the_end_hold_the_floor() -> None:
    model = TinyLM()
    _, scheduler = _schedule(model, warmup=2, total=6, min_lr=0.05)
    rates = [scheduler.step() for _ in range(12)]
    assert all(0.05 - 1e-15 <= rate <= 0.2 + 1e-15 for rate in rates)
    assert all(rate == pytest.approx(0.05, abs=1e-15) for rate in rates[5:])


def test_step_writes_the_rate_into_every_param_group() -> None:
    model = TinyLM()
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.token.weight], "lr": 0.2},
            {"params": [model.head.weight, model.head.bias], "lr": 0.2},
        ]
    )
    scheduler = WarmupCosineSchedule(optimizer, warmup_steps=2, total_steps=5, min_lr=0.02)
    returned = scheduler.step()
    assert returned == pytest.approx(0.1, abs=1e-15)
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([0.1, 0.1])
    assert scheduler.get_last_lr() == pytest.approx([0.1, 0.1])
    # The list returned by get_last_lr is a copy, not the internal buffer.
    scheduler.get_last_lr().append(99.0)
    assert len(scheduler.get_last_lr()) == 2


def test_base_lr_defaults_to_the_optimizer_rate() -> None:
    model = TinyLM()
    optimizer = _make_optimizer(model, lr=0.03)
    scheduler = WarmupCosineSchedule(optimizer, warmup_steps=2, total_steps=4)
    assert scheduler.base_lr == pytest.approx(0.03)
    assert scheduler.step() == pytest.approx(0.015)


def test_no_warmup_starts_at_the_peak_and_ends_at_the_floor() -> None:
    model = TinyLM()
    _, scheduler = _schedule(model, warmup=0, total=5, min_lr=0.0)
    rates = [scheduler.step() for _ in range(5)]
    assert rates[0] == pytest.approx(0.2, abs=1e-15)
    assert rates[-1] == pytest.approx(0.0, abs=1e-15)
    assert len(rates) == 5


def test_schedule_is_deterministic() -> None:
    first_model, second_model = TinyLM(), TinyLM()
    first_model.load_state_dict(second_model.state_dict())
    _, first = _schedule(first_model, warmup=2, total=7, min_lr=0.005)
    _, second = _schedule(second_model, warmup=2, total=7, min_lr=0.005)
    assert [first.step() for _ in range(9)] == [second.step() for _ in range(9)]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"warmup_steps": 0, "total_steps": 0}, "total_steps"),
        ({"warmup_steps": -1, "total_steps": 4}, "warmup_steps"),
        ({"warmup_steps": 5, "total_steps": 4}, "cannot exceed"),
        ({"warmup_steps": 1, "total_steps": 4, "min_lr": -0.1}, "min_lr"),
        ({"warmup_steps": 1, "total_steps": 4, "min_lr": 0.5}, "cannot exceed base_lr"),
    ],
)
def test_impossible_configurations_fail_loudly(kwargs: dict, message: str) -> None:
    model = TinyLM()
    optimizer = _make_optimizer(model)
    with pytest.raises(ValueError, match=message):
        WarmupCosineSchedule(optimizer, **kwargs)


def test_a_non_optimizer_is_rejected() -> None:
    with pytest.raises(TypeError, match="param_groups"):
        WarmupCosineSchedule(object(), warmup_steps=1, total_steps=2)


# ---------------------------------------------------------------------------
# train_with_schedule
# ---------------------------------------------------------------------------
def _train(seed: int, grad_clip: float | None, epochs: int = 2) -> tuple[list[float], list[float], nn.Module]:
    torch.manual_seed(seed)
    model = TinyLM()
    train_loader, val_loader = _make_loaders()
    optimizer = _make_optimizer(model)
    scheduler = WarmupCosineSchedule(
        optimizer, warmup_steps=2, total_steps=epochs * len(train_loader), min_lr=0.01
    )
    train_losses, val_losses = train_with_schedule(
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        torch.device("cpu"),
        num_epochs=epochs,
        eval_freq=1,
        eval_iter=1,
        grad_clip=grad_clip,
    )
    return train_losses, val_losses, model


def test_train_returns_two_equally_long_finite_loss_lists() -> None:
    train_losses, val_losses, _ = _train(seed=3, grad_clip=1.0)
    steps = 2 * 2  # epochs * batches per epoch
    assert len(train_losses) == steps
    assert len(val_losses) == steps
    assert all(isinstance(value, float) and math.isfinite(value) for value in train_losses)
    assert all(isinstance(value, float) and math.isfinite(value) for value in val_losses)
    # A randomly initialised model starts near the uniform-guessing loss, ln(V).
    assert abs(train_losses[0] - math.log(VOCAB)) < 0.5


def test_training_is_repeatable_on_a_fixed_seed() -> None:
    first = _train(seed=11, grad_clip=1.0)
    second = _train(seed=11, grad_clip=1.0)
    assert first[0] == pytest.approx(second[0], rel=1e-12, abs=1e-12)
    assert first[1] == pytest.approx(second[1], rel=1e-12, abs=1e-12)
    for name, tensor in first[2].state_dict().items():
        assert torch.equal(tensor, second[2].state_dict()[name]), name


def test_gradient_clipping_bounds_the_update() -> None:
    """A hard clip must shrink the parameter move compared with an unclipped run."""
    clipped_losses, _, clipped_model = _train(seed=5, grad_clip=0.001)
    free_losses, _, free_model = _train(seed=5, grad_clip=None)
    assert len(clipped_losses) == len(free_losses)
    torch.manual_seed(5)
    reference = TinyLM()
    clipped_norm = sum(
        (value - start).pow(2).sum().item()
        for value, start in zip(clipped_model.parameters(), reference.parameters(), strict=False)
    )
    free_norm = sum(
        (value - start).pow(2).sum().item()
        for value, start in zip(free_model.parameters(), reference.parameters(), strict=False)
    )
    assert clipped_norm < free_norm


def test_gradient_norm_after_clipping_never_exceeds_the_threshold() -> None:
    torch.manual_seed(0)
    model = TinyLM()
    train_loader, _ = _make_loaders()
    inputs, targets = next(iter(train_loader))
    optimizer = _make_optimizer(model)
    for inputs_batch, targets_batch in [(inputs, targets)]:
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs_batch)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets_batch.flatten())
        loss.backward()
        pre_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.25)
        post_clip = torch.sqrt(
            sum(parameter.grad.pow(2).sum() for parameter in model.parameters() if parameter.grad is not None)
        )
        assert post_clip.item() <= 0.25 + 1e-6
        assert pre_clip.item() >= post_clip.item()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_epochs": 0}, "num_epochs"),
        ({"eval_freq": 0}, "eval_freq"),
        ({"eval_iter": 0}, "eval_iter"),
        ({"grad_clip": 0.0}, "grad_clip"),
        ({"grad_clip": -1.0}, "grad_clip"),
    ],
)
def test_training_loop_rejects_bad_cadence(kwargs: dict, message: str) -> None:
    torch.manual_seed(0)
    model = TinyLM()
    train_loader, val_loader = _make_loaders()
    optimizer = _make_optimizer(model)
    scheduler = WarmupCosineSchedule(optimizer, warmup_steps=1, total_steps=4)
    arguments = {
        "model": model,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "device": torch.device("cpu"),
        "num_epochs": 2,
        "eval_freq": 1,
        "eval_iter": 1,
        "grad_clip": 1.0,
    }
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        train_with_schedule(**arguments)
