"""Cross-entropy, perplexity, and the simple next-token pretraining loop.

Three measurements and one loop turn a language model from random weights into
something that writes.  Each piece answers a different question:

* :func:`calc_loss_batch` asks "how surprised was the model by one batch of
  targets?" -- it flattens the ``(B, T, V)`` logits to ``(B*T, V)`` and the
  ``(B, T)`` targets to ``(B*T,)`` so that a single call to
  :func:`torch.nn.functional.cross_entropy` grades every predicted position.
* :func:`calc_loss_loader` averages that number over the batches of a data
  loader, which is how one loss value describes a whole split.
* :func:`evaluate_model` takes that average on the training and validation
  splits with dropout switched off and gradients switched off, so the two
  numbers are comparable from one evaluation to the next.
* :func:`train_model_simple` is the loop that connects the loss to the
  optimizer: zero the gradients, forward, backward, step -- then every
  ``eval_freq`` updates print the two losses and, at the end of every epoch,
  continue the ``start_context`` for ``max_new_tokens`` greedy tokens so you
  can read the model's progress instead of only measuring it.

Under the cross-entropy convention used everywhere in the course, the loss and
the model's **perplexity** are two views of the same number:
``perplexity = exp(loss)``.  The loop reports loss because it is cheaper to
average and compare; perplexity is the interpretable version, the effective
number of tokens the model is choosing between.

The module matches the contract in ``INTERFACES.md`` and is verified against the
notebook's inline implementation on seeded tensors.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol, runtime_checkable

import torch
import torch.nn.functional as F

from from_scratch_lib.book1.gpt import generate_text_simple

__all__ = ["calc_loss_batch", "calc_loss_loader", "evaluate_model", "train_model_simple"]


@runtime_checkable
class Tokenizer(Protocol):
    """The two tokenizer abilities the training loop needs.

    A next-token loop works with any object that can turn a prompt string into
    ids (:meth:`encode`) and ids back into text (:meth:`decode`).  Both the
    course's word-level tokenizer and GPT-2's byte-pair encoding satisfy this
    protocol, so the loop never depends on which one produced the ids.
    """

    def encode(self, text: str) -> list[int]:
        """Return the token ids of ``text``."""
        ...

    def decode(self, token_ids: Sequence[int]) -> str:
        """Return the text spelled by ``token_ids``."""
        ...


def _check_device(device: str | torch.device) -> torch.device:
    """Return *device* as a :class:`torch.device`, rejecting nonsense early."""
    try:
        resolved = torch.device(device)
    except (RuntimeError, TypeError) as error:
        raise ValueError(f"device must be a torch device or device string, got {device!r}") from error
    return resolved


def calc_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: torch.nn.Module,
    device: str | torch.device,
) -> torch.Tensor:
    """Return the mean next-token cross-entropy of one ``(B, T)`` batch.

    The model maps ``(B, T)`` ids to ``(B, T, V)`` logits, but
    :func:`torch.nn.functional.cross_entropy` grades a flat batch: one row of
    ``V`` scores per predicted token and one ``int64`` target per row.  Flattening
    merges the batch and time axes, ``(B, T, V) -> (B*T, V)`` and
    ``(B, T) -> (B*T,)``, without reordering anything, so position ``t`` of row
    ``b`` still lands next to its own target.

    Args:
        input_batch: ``(B, T)`` integer input ids.
        target_batch: ``(B, T)`` integer targets; ``target_batch[b, t]`` is the
            id that position ``(b, t)`` should predict.
        model: Any module mapping ``(B, T)`` ids to ``(B, T, V)`` logits.
        device: Device the batch and the model live on.  The batches are moved
            with ``.to(device)`` before the forward pass.

    Returns:
        A scalar ``float32`` tensor: the mean of the per-token losses.

    Raises:
        ValueError: if the two batches are not 2-D, if their shapes differ, or
            if ``device`` is not a valid device specification.
    """
    device = _check_device(device)
    if input_batch.dim() != 2 or target_batch.dim() != 2:
        raise ValueError(
            "input_batch and target_batch must both have shape (B, T), got "
            f"{tuple(input_batch.shape)} and {tuple(target_batch.shape)}"
        )
    if input_batch.shape != target_batch.shape:
        raise ValueError(
            "input_batch and target_batch must have the same shape, got "
            f"{tuple(input_batch.shape)} and {tuple(target_batch.shape)}"
        )

    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


@torch.no_grad()
def calc_loss_loader(
    data_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    model: torch.nn.Module,
    device: str | torch.device,
    num_batches: int | None = None,
) -> float:
    """Average :func:`calc_loss_batch` over the batches of *data_loader*.

    With ``num_batches=None`` every batch is used, which is the honest estimate
    of the split's loss.  Passing a smaller ``num_batches`` uses only the first
    batches, which is the cheap estimate the training loop prints so that
    evaluation does not dominate the run time.  A value larger than the number of
    batches is clamped to the number available, never padded.

    Args:
        data_loader: Iterable of ``(inputs, targets)`` pairs shaped ``(B, T)``.
        model: The model being measured; it is used as-is, so switch it to
            ``eval()`` first when it contains dropout.
        device: Device the batches and the model live on.
        num_batches: How many batches to average; ``None`` means all of them.

    Returns:
        The average loss as a Python ``float``.  An empty loader returns
        ``float("nan")`` because there is no batch to average.

    Raises:
        ValueError: if ``num_batches`` is not a positive integer.
    """
    if num_batches is not None and num_batches < 1:
        raise ValueError(f"num_batches must be a positive integer or None, got {num_batches}")
    if len(data_loader) == 0:  # type: ignore[arg-type]
        return float("nan")
    if num_batches is None:
        num_batches = len(data_loader)  # type: ignore[arg-type]
    else:
        num_batches = min(num_batches, len(data_loader))  # type: ignore[arg-type]

    total_loss = 0.0
    for index, (input_batch, target_batch) in enumerate(data_loader):
        if index >= num_batches:
            break
        total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total_loss / num_batches


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: str | torch.device,
    eval_iter: int,
) -> tuple[float, float]:
    """Return ``(train_loss, val_loss)`` estimated on ``eval_iter`` batches each.

    The model is switched to ``eval()`` for the measurement, which turns dropout
    off and freezes the optimizer's view of the network, and switched back to
    ``train()`` before returning, because the training loop keeps running after
    it.  Gradient tracking is disabled by the :func:`torch.no_grad` decorator:
    measuring the loss must not build a graph.

    Args:
        model: The model being trained.
        train_loader: Batches drawn from the training split.
        val_loader: Batches drawn from the validation split; they must never
            appear in an optimizer step.
        device: Device the batches and the model live on.
        eval_iter: Number of batches averaged per estimate.

    Returns:
        A pair of Python floats, training loss first.

    Raises:
        ValueError: if ``eval_iter`` is not positive.
    """
    if eval_iter < 1:
        raise ValueError(f"eval_iter must be a positive integer, got {eval_iter}")
    model.eval()
    train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
    val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


@torch.no_grad()
def _generate_and_print_sample(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    device: torch.device,
    start_context: str,
    max_new_tokens: int,
) -> None:
    """Print one greedy continuation of *start_context* for a quick visual check."""
    model.eval()
    context_size = _context_size(model)
    encoded = torch.tensor([tokenizer.encode(start_context)], dtype=torch.long, device=device)
    token_ids = generate_text_simple(
        model=model, idx=encoded, max_new_tokens=max_new_tokens, context_size=context_size
    )
    print(tokenizer.decode(token_ids[0].tolist()).replace("\n", " "))
    model.train()


def _context_size(model: torch.nn.Module) -> int:
    """Return the context window a model was built for.

    The course's :class:`~from_scratch_lib.book1.gpt.GPTModel` records it as
    ``context_length``; the positional embedding table is the fallback for a
    model that only exposes that table.
    """
    context_length = getattr(model, "context_length", None)
    if isinstance(context_length, int) and context_length > 0:
        return context_length
    try:
        return int(model.pos_emb.weight.shape[0])  # type: ignore[attr-defined]
    except AttributeError as error:
        raise ValueError(
            "model must expose context_length or a positional embedding table "
            "(pos_emb) so the sample can be generated"
        ) from error


def train_model_simple(
    model: torch.nn.Module,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: str | torch.device,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer: Tokenizer,
    max_new_tokens: int = 50,
) -> tuple[list[float], list[float]]:
    """Pretrain a next-token model for ``num_epochs`` passes over the training set.

    Every batch follows the order that makes PyTorch training correct:
    ``optimizer.zero_grad()`` clears the previous batch's gradients, the forward
    pass and ``loss.backward()`` build this batch's gradients, and
    ``optimizer.step()`` applies them.  Skipping the first call does not raise --
    it silently sums the gradients of consecutive batches, so the update size
    depends on the batch history instead of on the current batch.

    Every ``eval_freq`` updates the two losses are measured on ``eval_iter``
    batches and printed in the compact ``Ep ... (Step ...)`` form; after every
    epoch one continuation of ``start_context`` is printed so progress can be
    read as text.  The evaluation losses are returned; the generated sample is
    only printed.

    Args:
        model: Model mapping ``(B, T)`` ids to ``(B, T, V)`` logits.
        train_loader: Batches the optimizer learns from.
        val_loader: Batches used only to measure generalization.
        optimizer: Any ``torch.optim.Optimizer`` over the model's parameters.
        device: Device the model and the batches are moved to.
        num_epochs: Number of complete passes over ``train_loader``.
        eval_freq: Evaluate every ``eval_freq`` updates, starting at update 0.
        eval_iter: Number of batches averaged per evaluation.
        start_context: Prompt whose continuation is printed after every epoch.
        tokenizer: Any object with ``encode`` and ``decode`` (see :class:`Tokenizer`).
        max_new_tokens: Tokens generated in the printed sample.

    Returns:
        ``(train_losses, val_losses)``.  Both lists have one entry per
        evaluation and therefore the same length; entry ``i`` is the pair printed
        at update ``i * eval_freq``.

    Raises:
        ValueError: if an epoch count, evaluation cadence, evaluation width, or
            token budget is negative or zero where it must be positive.
    """
    if num_epochs < 1:
        raise ValueError(f"num_epochs must be a positive integer, got {num_epochs}")
    if eval_freq < 1:
        raise ValueError(f"eval_freq must be a positive integer, got {eval_freq}")
    if eval_iter < 1:
        raise ValueError(f"eval_iter must be a positive integer, got {eval_iter}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")

    device = _check_device(device)
    model.to(device)
    train_losses: list[float] = []
    val_losses: list[float] = []
    global_step = -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            global_step += 1
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(
                    f"Ep {epoch + 1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
                )
        _generate_and_print_sample(
            model, tokenizer, device, start_context, max_new_tokens
        )
    return train_losses, val_losses
