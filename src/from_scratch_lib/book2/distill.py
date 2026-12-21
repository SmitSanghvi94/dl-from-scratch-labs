"""Distil reasoning behaviour from a teacher model into a student (M9.8).

The lesson notebook ``09_reasoning_rl/m09_08_distillation.ipynb`` builds each
piece inline before this module exists: a whitespace tokenizer, the answer-only
cross-entropy that the DeepSeek-R1 recipe trains on, the soft-target KL term of
Hinton-style knowledge distillation, and the single optimization step that mixes
the two.  This module is the cleaned-up, typed version of that code, and
``INTERFACES.md`` fixes the public surface:

* ``distillation_loss`` combines a hard cross-entropy term (the teacher's chosen
  tokens) with a temperature-scaled KL term (the teacher's whole next-token
  distribution) and returns one scalar to back-propagate.
* ``teacher_completions`` samples teacher text for a list of problems with greedy
  decoding, which is the dataset-generation step of hard distillation.
* ``distill_step`` performs one optimizer step of student training: freeze the
  teacher's view of the batch, score the student, back-propagate, update.

Two design notes.  First, a "teacher" is only a callable that maps ``(B, T)``
integer token ids to ``(B, T, V)`` logits.  Hard distillation needs just its
text, which is why the book can distil from an API-only model; soft distillation
needs the full distribution, which is why this module can also accept a local
teacher.  Second, labels use ``-100`` for every position that must not be
supervised -- prompt tokens and padding -- which is the sentinel
``torch.nn.functional.cross_entropy`` already understands.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

__all__ = ["distillation_loss", "teacher_completions", "distill_step"]

#: Label value that means "do not supervise this position".
_IGNORE_INDEX = -100


def _as_logits(tensor: Any, name: str) -> torch.Tensor:
    """Validate one model's ``(B, T, V)`` logits and return them as a tensor.

    Raises:
        ValueError: if ``tensor`` is not a 3-D tensor with a non-empty vocabulary.
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a tensor, got {type(tensor).__name__}")
    if tensor.ndim != 3:
        raise ValueError(f"{name} must have shape (B, T, V), got shape {tuple(tensor.shape)}")
    if tensor.shape[-1] < 1:
        raise ValueError(f"{name} must have a non-empty vocabulary axis")
    return tensor


def _as_labels(labels: Any, logits: torch.Tensor) -> torch.Tensor:
    """Validate ``labels`` and return an int64 ``(B, T)`` tensor on the logits' device.

    Raises:
        ValueError: if the labels are not integer-typed, are not ``(B, T)``, or match
            the logits' batch/sequence axes incorrectly.
    """
    try:
        tensor = torch.as_tensor(labels)
    except (TypeError, ValueError, RuntimeError) as exc:  # ragged or non-numeric input
        raise ValueError(f"labels must be a tensor of token ids, got {labels!r}") from exc
    if tensor.is_floating_point() or tensor.dtype == torch.bool:
        raise ValueError(f"labels must hold integer token ids, got dtype {tensor.dtype}")
    if tensor.ndim != 2:
        raise ValueError(f"labels must have shape (B, T), got shape {tuple(tensor.shape)}")
    if tuple(tensor.shape) != tuple(logits.shape[:2]):
        raise ValueError(
            "labels must match the logits' (B, T) prefix, got "
            f"labels {tuple(tensor.shape)} for logits {tuple(logits.shape)}"
        )
    labels_long = tensor.to(device=logits.device, dtype=torch.long)
    if not bool(labels_long.ne(_IGNORE_INDEX).any()):
        raise ValueError(
            "labels must supervise at least one position; every entry is "
            f"{_IGNORE_INDEX}, so the loss would be undefined"
        )
    return labels_long


def _switch_to_eval(model: Any) -> bool:
    """Put a model-like callable into evaluation mode and report its previous flag.

    A plain function has no ``eval``/``train`` methods and is left alone, which keeps
    the helpers usable with the closures used in tests and notebooks.
    """
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    return was_training


def _restore_mode(model: Any, was_training: bool) -> None:
    """Undo :func:`_switch_to_eval` when the model was training before the call."""
    if was_training and hasattr(model, "train"):
        model.train()


def _check_temperature(temperature: Any) -> float:
    """Return ``temperature`` as a positive finite float.

    Raises:
        ValueError: if the temperature is not a finite positive number.
    """
    try:
        value = float(temperature)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"temperature must be a positive number, got {temperature!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"temperature must be a positive finite number, got {value!r}")
    return value


def _check_alpha(alpha: Any) -> float:
    """Return ``alpha`` as a float inside ``[0, 1]``.

    Raises:
        ValueError: if ``alpha`` is outside the closed unit interval.
    """
    try:
        value = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {value!r}")
    return value


def _hard_ce(student_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Answer-only cross-entropy: one teacher token per supervised position.

    ``float32`` cross-entropy in one call, with ``-100`` positions skipped.  The
    average is per supervised token, not per sequence, so a long trace and a short
    answer contribute comparable numbers.
    """
    vocab = student_logits.shape[-1]
    return F.cross_entropy(
        student_logits.reshape(-1, vocab),
        labels.reshape(-1),
        ignore_index=_IGNORE_INDEX,
    )


def _soft_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Temperature-scaled forward KL from the teacher distribution to the student.

    ``F.kl_div`` expects *log* probabilities as its input, so the student side goes
    through ``F.log_softmax``; the teacher side supplies ordinary probabilities.
    Only supervised positions are compared, because the prompt is context, not a
    target.  The factor ``temperature ** 2`` restores the gradient scale that the
    division by ``temperature`` removed (Hinton et al., 2015).
    """
    mask = labels.ne(_IGNORE_INDEX)
    student_log_probs = F.log_softmax(student_logits[mask] / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits.detach()[mask] / temperature, dim=-1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * temperature**2


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 2.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Return the combined hard/soft distillation loss for one batch.

    The two terms answer different questions about the same position.  The hard
    term, a cross-entropy against the teacher's chosen token, asks "did you put
    enough probability on the token the teacher actually said?"  The soft term, a
    KL divergence against the teacher's full distribution, also asks what the
    student does with the tokens the teacher nearly said.  ``alpha`` sets the mix:
    ``alpha=1.0`` is the book's hard-only recipe, ``alpha=0.0`` is pure soft
    distillation, and anything between is the classic combined objective.

    Args:
        student_logits: ``(B, T, V)`` logits produced by the trainable student.
        teacher_logits: ``(B, T, V)`` logits from the frozen teacher; gradients are
            not propagated into them.
        labels: ``(B, T)`` integer ids; ``-100`` marks prompt positions and padding.
        temperature: Soft-target temperature ``T > 0``.  Larger values flatten the
            teacher's distribution and expose more of its near-miss preferences.
        alpha: Weight of the hard term in ``[0, 1]``; ``1 - alpha`` weights the soft
            term.

    Returns:
        A 0-dim tensor: ``alpha * hard_ce + (1 - alpha) * T**2 * KL(teacher || student)``,
        averaged over supervised tokens.

    Raises:
        ValueError: if shapes, dtypes, ``temperature``, ``alpha``, or the supervised
            positions are unusable.
    """
    student = _as_logits(student_logits, "student_logits")
    teacher = _as_logits(teacher_logits, "teacher_logits")
    if student.shape != teacher.shape:
        raise ValueError(
            "student and teacher logits must have the same (B, T, V) shape, got "
            f"{tuple(student.shape)} and {tuple(teacher.shape)}"
        )
    label_ids = _as_labels(labels, student)
    temp = _check_temperature(temperature)
    hard_weight = _check_alpha(alpha)

    loss: torch.Tensor | None = None
    if hard_weight > 0.0:
        loss = hard_weight * _hard_ce(student, label_ids)
    if hard_weight < 1.0:
        soft = (1.0 - hard_weight) * _soft_kl(student, teacher, label_ids, temp)
        loss = soft if loss is None else loss + soft
    assert loss is not None  # alpha is checked to lie in [0, 1]
    return loss


@torch.no_grad()
def teacher_completions(
    teacher,
    tokenizer,
    problems: list[Any] | tuple[Any, ...],
    *,
    max_new_tokens: int = 256,
    device: str | torch.device = "cpu",
) -> list[dict]:
    """Generate one greedy teacher completion per problem (hard-distillation data).

    Each problem is rendered through ``tokenizer.encode``'s default chat template,
    the teacher is asked for the next token, the arg-max token is appended, and the
    loop repeats until the end-of-sequence id appears or ``max_new_tokens`` steps
    have run.  Greedy decoding is deliberate: the dataset should be reproducible,
    not diverse, and the teacher is frozen so nothing here needs gradients.

    Args:
        teacher: Callable mapping ``(B, T)`` ids to ``(B, T, V)`` logits.  When it
            exposes ``context_length``, only the most recent window is fed back so
            that a long generation cannot run past the model's limit.
        tokenizer: Object with ``encode(text) -> sequence of ids`` and
            ``decode(ids) -> str``; ``eos_token_id`` is used as the stopping id when
            present, and ``pad_token_id`` is not needed.
        problems: Items to solve.  A mapping is read through its ``"problem"`` key; a
            string is used as-is.
        max_new_tokens: Hard cap on generated tokens per problem, ``>= 1``.
        device: Device the prompt tensor is placed on; the teacher is assumed to live
            there.

    Returns:
        One dict per problem with keys ``"problem"`` (the text), ``"prompt_ids"``
        (the chat-wrapped prompt), ``"completion_ids"`` (the generated ids), and
        ``"completion"`` (their decoded text).

    Raises:
        ValueError: if ``max_new_tokens`` is not a positive integer or the teacher
            does not return ``(B, T, V)`` logits.
    """
    steps = int(max_new_tokens)
    if steps < 1:
        raise ValueError(f"max_new_tokens must be a positive integer, got {max_new_tokens!r}")

    was_training = _switch_to_eval(teacher)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    context = getattr(teacher, "context_length", None)
    results: list[dict] = []

    for item in problems:
        if isinstance(item, Mapping):
            text = str(item.get("problem", item))
        else:
            text = str(item)
        prompt_ids = [int(token) for token in tokenizer.encode(text)]
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated: list[int] = []
        for _ in range(steps):
            window = ids if context is None else ids[:, -int(context) :]
            logits = teacher(window)
            if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
                raise ValueError(
                    "teacher must return (B, T, V) logits, got "
                    f"{type(logits).__name__ if not isinstance(logits, torch.Tensor) else tuple(logits.shape)}"
                )
            next_id = int(logits[0, -1].argmax())
            if eos_id is not None and next_id == int(eos_id):
                break
            generated.append(next_id)
            ids = torch.cat(
                [ids, torch.tensor([[next_id]], dtype=torch.long, device=ids.device)], dim=1
            )
        results.append(
            {
                "problem": text,
                "prompt_ids": prompt_ids,
                "completion_ids": generated,
                "completion": tokenizer.decode(generated),
            }
        )

    if was_training:
        _restore_mode(teacher, was_training)
    return results


def distill_step(
    student,
    teacher,
    batch: Mapping[str, Any],
    optimizer,
    *,
    temperature: float = 2.0,
    alpha: float = 0.5,
) -> dict:
    """Run one student optimization step on one batch and report its losses.

    The teacher is read inside ``torch.no_grad()`` and its training flag is
    restored, so a teacher shared with other code is never left in evaluation mode.
    The student's parameter gradients are measured *before* the optimizer step, then
    the step is applied, so the reported ``grad_norm`` describes the update that was
    actually used.

    Args:
        student: Callable mapping ``(B, T)`` ids to ``(B, T, V)`` trainable logits.
        teacher: Callable with the same input/output contract; frozen by construction.
        batch: Mapping with ``"input_ids"`` ``(B, T)`` and ``"labels"`` ``(B, T)``;
            ``-100`` labels mark prompt positions and padding.
        optimizer: A ``torch.optim.Optimizer`` bound to the student's parameters.
        temperature: Soft-target temperature passed to :func:`distillation_loss`.
        alpha: Hard/soft mix passed to :func:`distillation_loss`.

    Returns:
        ``{"loss", "ce_loss", "kl_loss", "grad_norm"}`` as plain Python numbers.
        ``ce_loss`` or ``kl_loss`` is ``None`` when that term's weight is exactly
        zero.

    Raises:
        ValueError: if the batch is missing keys, has unusable shapes/dtypes, or the
            models return logits that do not line up with the ids.
    """
    try:
        input_ids = batch["input_ids"]
        labels = batch["labels"]
    except (KeyError, TypeError) as exc:
        raise ValueError("batch must be a mapping with 'input_ids' and 'labels'") from exc

    ids = torch.as_tensor(input_ids)
    if ids.is_floating_point() or ids.dtype == torch.bool:
        raise ValueError(f"input_ids must hold integer token ids, got dtype {ids.dtype}")
    if ids.ndim != 2:
        raise ValueError(f"input_ids must have shape (B, T), got shape {tuple(ids.shape)}")
    ids = ids.to(dtype=torch.long)
    label_ids = torch.as_tensor(labels)
    if tuple(label_ids.shape) != tuple(ids.shape):
        raise ValueError(
            f"labels must have the same shape as input_ids, got {tuple(label_ids.shape)} "
            f"and {tuple(ids.shape)}"
        )
    label_ids = label_ids.to(device=ids.device, dtype=torch.long)

    was_training = _switch_to_eval(teacher)
    with torch.no_grad():
        teacher_logits = teacher(ids)
    _restore_mode(teacher, was_training)
    teacher_logits = _as_logits(teacher_logits, "teacher logits")

    optimizer.zero_grad(set_to_none=True)
    student_logits = student(ids)
    student_logits = _as_logits(student_logits, "student logits")
    loss = distillation_loss(
        student_logits, teacher_logits, label_ids, temperature=temperature, alpha=alpha
    )
    loss.backward()

    grad_total = 0.0
    for parameter in student.parameters():
        if parameter.grad is not None:
            grad_total += float(parameter.grad.detach().pow(2).sum())
    grad_norm = math.sqrt(grad_total)
    optimizer.step()

    hard_weight = _check_alpha(alpha)
    temp = _check_temperature(temperature)
    detached = student_logits.detach()
    ce_loss = float(_hard_ce(detached, label_ids)) if hard_weight > 0.0 else None
    kl_loss = (
        float(_soft_kl(detached, teacher_logits, label_ids, temp)) if hard_weight < 1.0 else None
    )
    return {
        "loss": float(loss.detach()),
        "ce_loss": ce_loss,
        "kl_loss": kl_loss,
        "grad_norm": grad_norm,
    }
