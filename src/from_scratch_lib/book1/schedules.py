"""Learning-rate schedules and the stabilised training loop from book 1.

Three ideas from the source book's "bells and whistles" appendix live here, and
they are easiest to remember as one sentence each:

* **warmup** raises the learning rate linearly from a tiny value to the rate the
  optimizer was built with, so the first few hundred updates cannot throw the
  weights sideways;
* **cosine decay** then walks the rate back down along a half cosine, finishing
  exactly on a floor value (``min_lr``), which lets the run settle instead of
  bouncing around near the end;
* **gradient clipping** rescales the whole gradient vector whenever its L2 norm
  exceeds a threshold, so one unusually steep batch cannot dominate an update.

``WarmupCosineSchedule`` implements the first two as a small scheduler and
``train_with_schedule`` wires all three into a next-token training loop.

Nothing here is specific to a particular model or optimizer.  The scheduler only
touches the two things every :class:`torch.optim.Optimizer` exposes — its
``param_groups`` list (each entry is a dict holding that group's ``lr``) and its
``step()`` method — and the training loop expects a model that maps integer token
ids ``(B, T)`` to logits ``(B, T, vocab_size)``.

Example:
    >>> model = torch.nn.Linear(1, 1)          # doctest: +SKIP
    >>> optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    >>> scheduler = WarmupCosineSchedule(optimizer, warmup_steps=10, total_steps=100)
    >>> for _ in range(100):
    ...     optimizer.zero_grad()
    ...     ...                                   # forward + backward here
    ...     scheduler.step()                      # writes the rate for this update
    ...     optimizer.step()
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__all__ = ["WarmupCosineSchedule", "train_with_schedule"]


class WarmupCosineSchedule:
    """Linear warmup followed by a half-cosine decay to ``min_lr``.

    The schedule is defined for *update indices* ``0, 1, 2, ...``.  Update ``s``
    uses

    .. code-block:: text

        s < warmup          : base_lr * (s + 1) / warmup_steps
        warmup <= s < total : min_lr + (base_lr - min_lr) * 0.5 *
                              (1 + cos(pi * (s - warmup) / (total - 1 - warmup)))
        s >= total          : min_lr

    so the peak ``base_lr`` is reached exactly on update ``warmup_steps - 1`` and
    the floor ``min_lr`` is reached exactly on update ``total_steps - 1``.  Both
    endpoints are exact rather than sampled from a curve, which is what makes the
    schedule easy to test.

    Args:
        optimizer: Any ``torch.optim.Optimizer``.  Its learning rate is read from
            the first group when ``base_lr`` is omitted, and every group receives
            the same scheduled rate.
        warmup_steps: Number of linear warmup updates.  Zero means "no warmup":
            update 0 already uses ``base_lr``.
        total_steps: Number of updates the schedule spans, usually
            ``len(train_loader) * num_epochs``.
        min_lr: Floor of the decay.  Must be non-negative and no larger than the
            peak rate.
        base_lr: Peak learning rate.  Defaults to ``optimizer.param_groups[0]["lr"]``.

    Raises:
        TypeError: if ``optimizer`` has no ``param_groups`` attribute.
        ValueError: if the steps or the rates cannot describe a real schedule.

    Note:
        Constructing the scheduler does *not* change the optimizer's learning
        rate; the first write happens on the first call to :meth:`step`.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 0.0,
        base_lr: float | None = None,
    ) -> None:
        if not hasattr(optimizer, "param_groups") or not hasattr(optimizer, "step"):
            raise TypeError(
                "optimizer must expose 'param_groups' and 'step()', got "
                f"{type(optimizer).__name__}"
            )
        if total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {total_steps}")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
        if warmup_steps > total_steps:
            raise ValueError(
                f"warmup_steps ({warmup_steps}) cannot exceed total_steps ({total_steps})"
            )
        if min_lr < 0.0:
            raise ValueError(f"min_lr must be non-negative, got {min_lr}")
        if base_lr is None:
            base_lr = float(optimizer.param_groups[0]["lr"])
        base_lr = float(base_lr)
        if base_lr <= 0.0:
            raise ValueError(f"base_lr must be positive, got {base_lr}")
        if min_lr > base_lr:
            raise ValueError(f"min_lr ({min_lr}) cannot exceed base_lr ({base_lr})")

        self.optimizer = optimizer
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.min_lr = float(min_lr)
        self.base_lr = base_lr
        self._step = -1
        self._last_lr = [float(group["lr"]) for group in optimizer.param_groups]

    def _lr_at(self, step: int) -> float:
        """Return the learning rate used by update number ``step`` (0-indexed)."""
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.base_lr * (step + 1) / self.warmup_steps
        if step >= self.total_steps:
            return self.min_lr
        decay_steps = self.total_steps - 1 - self.warmup_steps
        if decay_steps <= 0:
            progress = 1.0
        else:
            progress = (step - self.warmup_steps) / decay_steps
        progress = min(max(progress, 0.0), 1.0)
        return self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    def step(self) -> float:
        """Advance one update and write its learning rate into every param group.

        Returns:
            The learning rate written into the groups.
        """
        self._step += 1
        lr = self._lr_at(self._step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self._last_lr = [float(group["lr"]) for group in self.optimizer.param_groups]
        return lr

    def get_last_lr(self) -> list[float]:
        """Return the learning rate of every param group, in group order."""
        return list(self._last_lr)


def _calc_loss_loader(
    model: torch.nn.Module,
    data_loader,
    device: str | torch.device,
    num_batches: int,
) -> float:
    """Average next-token cross-entropy over at most ``num_batches`` batches."""
    model.eval()
    total = 0.0
    seen = 0
    with torch.no_grad():
        for index, (inputs, targets) in enumerate(data_loader):
            if index >= num_batches:
                break
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            total += F.cross_entropy(logits.flatten(0, 1), targets.flatten()).item()
            seen += 1
    if seen == 0:
        return float("nan")
    return total / seen


def train_with_schedule(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineSchedule,
    device: str | torch.device,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    grad_clip: float | None = 1.0,
) -> tuple[list[float], list[float]]:
    """Train a next-token model with clipping and a warmup/cosine schedule.

    Each update follows the same order: zero the gradients, forward, backward,
    clip the gradient norm (when ``grad_clip`` is set), advance the scheduler so
    the new learning rate is in place, then step the optimizer.  The clipping
    therefore happens *before* the update it protects, and the schedule is
    sampled *before* the update that consumes it.

    Args:
        model: Maps ``(B, T)`` integer token ids to logits ``(B, T, vocab_size)``.
        train_loader: Iterable of ``(inputs, targets)`` batches.
        val_loader: Same format, used only for evaluation.
        optimizer: Any ``torch.optim.Optimizer``.
        scheduler: A :class:`WarmupCosineSchedule` over the same optimizer.
        device: Device the batches and the model live on.
        num_epochs: Number of passes over ``train_loader``.
        eval_freq: Evaluate every ``eval_freq`` updates, starting at update 0.
        eval_iter: Number of batches averaged per loss estimate.
        grad_clip: Maximum L2 norm of the gradient vector, or ``None`` to skip
            clipping.

    Returns:
        ``(train_losses, val_losses)``, both indexed by evaluation, so the two
        lists always have the same length.
    """
    if num_epochs <= 0:
        raise ValueError(f"num_epochs must be positive, got {num_epochs}")
    if eval_freq <= 0:
        raise ValueError(f"eval_freq must be positive, got {eval_freq}")
    if eval_iter <= 0:
        raise ValueError(f"eval_iter must be positive, got {eval_iter}")
    if grad_clip is not None and grad_clip <= 0:
        raise ValueError(f"grad_clip must be positive or None, got {grad_clip}")

    model.to(device)
    train_losses: list[float] = []
    val_losses: list[float] = []
    global_step = -1

    for _epoch in range(num_epochs):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scheduler.step()
            optimizer.step()
            if global_step % eval_freq == 0:
                train_losses.append(
                    _calc_loss_loader(model, train_loader, device, eval_iter)
                )
                val_losses.append(
                    _calc_loss_loader(model, val_loader, device, eval_iter)
                )
                # Evaluation switches the model to eval mode; the next training
                # update must not inherit that state (dropout would stay off).
                model.train()
    return train_losses, val_losses
