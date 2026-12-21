"""Parameter-efficient fine-tuning with low-rank adapters (LoRA).

Full fine-tuning has a bill attached to it: every weight in the model becomes a
trainable number, so the optimizer needs a gradient and two moment buffers for
each of them, and the tuned result is a whole new copy of the model on disk.
LoRA (low-rank adaptation) keeps that bill small.  It leaves every pretrained
weight exactly as it was and learns a *correction* to the layer's weight matrix,
with the correction forced to be low rank:

    y       = x @ W.T + bias            (the ordinary nn.Linear forward pass)
    y_lora  = y + alpha * (x @ A @ B)
    W.T     = W.T + alpha * (A @ B)     (the same result, fused)

``W`` is the layer's original weight stored in PyTorch's ``(out_features,
in_features)`` layout, ``A`` is ``in_features`` by ``rank``, ``B`` is ``rank`` by
``out_features``, and ``rank`` is a small number such as 4 or 16.  The adapter
therefore adds ``rank * (in_features + out_features)`` numbers instead of
``in_features * out_features``; for a square 768-wide projection with rank 16
that is 24,576 numbers instead of 589,824.

Design notes
------------
* **Zero is the right starting point.**  ``B`` is initialized to zeros, so the
  product ``A @ B`` is a zero matrix and ``LoRALinear.forward`` returns exactly
  ``base(x)`` before the first optimizer step.  Wrapping a layer cannot change
  the model's behaviour by accident; every change after that is something
  training chose.
* **``A`` uses the same initialization as ``nn.Linear``.**  ``kaiming_uniform_``
  with ``a=math.sqrt(5)`` gives the uniform bound ``1 / sqrt(fan_in)``, and
  PyTorch reads ``fan_in`` from a tensor's second dimension.  For a ``Linear``
  weight shaped ``(out_features, in_features)`` that is the input width; because
  ``A`` is stored as ``(in_features, rank)`` it is ``rank``, so ``A`` starts in
  ``[-1 / sqrt(rank), 1 / sqrt(rank)]`` with the gradient of ``B`` alive.  A zero
  ``A`` would make the gradient of ``B`` zero as well and training would never
  begin.
* **``alpha`` scales the update, exactly as in the source formulation.**  The
  adapter's contribution is multiplied by ``alpha`` as a plain factor rather
  than divided by ``rank``.  ``alpha`` therefore sets how loudly the adapter can
  speak; the usual advice is to pick it equal to, half of, or double the rank.
* **The base layer is frozen by construction.**  ``LoRALinear.__init__`` sets
  ``requires_grad_(False)`` on every parameter of ``base``, so forgetting the
  freeze loop cannot silently make full fine-tuning look like LoRA.
* **Targets are chosen by attribute name.**  ``apply_lora`` walks
  ``named_children()`` and replaces a child only when it is an ``nn.Linear``
  *and* its attribute name is in ``target_names``.  Names are what make the
  choice readable: ``W_query``/``W_key``/``W_value``/``out_proj`` are the four
  projections inside attention, while feed-forward projections live inside an
  ``nn.Sequential`` under the index names ``"0"`` and ``"2"``.  A second call
  with those names adapts the MLP as well.

The module matches the contract in ``INTERFACES.md`` and is verified against the
notebook's inline implementation on a seeded tensor.
"""

from __future__ import annotations

import math

import torch
from torch import nn

__all__ = [
    "DEFAULT_TARGET_NAMES",
    "LoRALinear",
    "apply_lora",
    "lora_parameters",
    "mark_only_lora_trainable",
]

#: Attribute names of the four attention projections in a GPT block.  These are
#: the layers the source chapter adapts first, because they are square and exist
#: once per block.
DEFAULT_TARGET_NAMES: tuple[str, ...] = ("W_query", "W_key", "W_value", "out_proj")


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank correction.

    The forward pass adds two terms::

        out = base(x)                        + alpha * (dropout(x) @ A @ B)
              (frozen pretrained weights)      (small trainable adapter)

    Args:
        base: The ``nn.Linear`` layer to adapt.  It is not copied: the same
            object becomes a child of the adapter, and every one of its
            parameters is frozen during construction.
        rank: Inner dimension ``r`` of the two adapter matrices.  Larger ranks
            can express more detailed corrections and cost more parameters.
            Must be a positive integer.
        alpha: Positive scale applied to the adapter's output.  A larger value
            lets the correction move the layer's output further.
        dropout: Probability of zeroing an input feature before it enters the
            adapter.  ``0.0`` disables it, which is the common default; it is
            applied only while the module is in training mode.

    Shape:
        ``(..., in_features) -> (..., out_features)``: identical to the wrapped
        layer, so an adapter can replace a linear layer without touching the
        code around it.  ``lora_A`` is ``(in_features, rank)`` and ``lora_B`` is
        ``(rank, out_features)``.

    Raises:
        ValueError: if ``base`` is not an ``nn.Linear``, ``rank`` is not a
            positive integer, ``alpha`` is not positive, or ``dropout`` is
            outside ``[0, 1)``.  The message names the offending value.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise ValueError(f"base must be a torch.nn.Linear, got {type(base).__name__}")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError(f"rank must be a positive integer, got {rank!r}")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha <= 0:
            raise ValueError(f"alpha must be a positive number, got {alpha!r}")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")

        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

        self.in_features: int = base.in_features
        self.out_features: int = base.out_features
        self.rank: int = int(rank)
        self.alpha: float = float(alpha)
        self.dropout: float = float(dropout)

        # A: small random start (the init nn.Linear uses), B: zeros.  The
        # product A @ B is therefore exactly zero at construction time.
        self.lora_A = nn.Parameter(torch.empty(self.in_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(self.rank, self.out_features))
        self.lora_dropout = nn.Dropout(self.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``base(x)`` plus the scaled low-rank correction.

        Args:
            x: Float tensor whose last dimension is ``in_features``.

        Returns:
            A tensor of the same leading shape with last dimension
            ``out_features``, on the input's device and dtype.

        Raises:
            ValueError: if the last dimension of ``x`` is not ``in_features``.
        """
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"x has last dimension {x.shape[-1]}, but this adapter wraps a layer "
                f"with in_features={self.in_features}"
            )
        adapter = self.lora_dropout(x) @ self.lora_A @ self.lora_B
        return self.base(x) + self.alpha * adapter

    def extra_repr(self) -> str:
        """Describe the adapter in ``print(model)`` output."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, dropout={self.dropout}"
        )


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_names: tuple[str, ...] = DEFAULT_TARGET_NAMES,
) -> int:
    """Replace matching ``nn.Linear`` children of *model* with :class:`LoRALinear`.

    The walk is recursive and depth-first: a child that is an ``nn.Linear`` with
    an attribute name listed in *target_names* is swapped in place with
    ``setattr``; every other child is descended into.  Because a
    :class:`LoRALinear` is not itself an ``nn.Linear``, a second call with the
    same names does not wrap an adapter inside an adapter — it only looks at the
    adapter's frozen ``base`` child, whose name is not a target.

    Args:
        model: Any ``nn.Module``; typically a GPT model or a block of one.
        rank: Inner dimension passed to every new adapter.
        alpha: Scale passed to every new adapter.
        target_names: Attribute names to adapt.  Defaults to the four attention
            projections.  Feed-forward projections inside an ``nn.Sequential``
            are named ``"0"`` and ``"2"``, so pass those names to adapt the MLP.

    Returns:
        The number of layers that were replaced.  Count it and compare it with
        the model you expected: a silent ``0`` usually means the names are
        wrong, not that the model has no linear layers.

    Raises:
        ValueError: if ``rank`` is not a positive integer or ``alpha`` is not
            positive, checked before any layer is touched.
    """
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"rank must be a positive integer, got {rank!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha <= 0:
        raise ValueError(f"alpha must be a positive number, got {alpha!r}")

    targets = tuple(target_names)
    replaced = 0
    for name, module in model.named_children():
        if isinstance(module, nn.Linear) and name in targets:
            setattr(model, name, LoRALinear(module, rank=rank, alpha=alpha))
            replaced += 1
        else:
            replaced += apply_lora(module, rank=rank, alpha=alpha, target_names=targets)
    return replaced


def lora_parameters(model: nn.Module) -> list[torch.nn.Parameter]:
    """Return the trainable adapter parameters inside *model*.

    Only the low-rank matrices ``lora_A`` and ``lora_B`` of every
    :class:`LoRALinear` are returned; frozen base weights are not.  The list is
    what an optimizer should be handed, so that a step cannot accidentally
    change a pretrained weight.

    Args:
        model: Any ``nn.Module`` that may contain :class:`LoRALinear` layers.

    Returns:
        A list of parameters in traversal order, two per adapter.  Empty when
        the model has no adapters.
    """
    parameters: list[torch.nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, LoRALinear):
            parameters.append(module.lora_A)
            parameters.append(module.lora_B)
    return parameters


def mark_only_lora_trainable(model: nn.Module) -> None:
    """Freeze every parameter of *model*, then unfreeze the adapters.

    The two passes are ordered on purpose.  Freezing first is what makes the
    function safe on a model that was just assembled: a freshly built layer has
    ``requires_grad=True`` by default, so the freeze pass clears all of it and
    the second pass hands back exactly ``lora_A``/``lora_B``.

    Args:
        model: Any ``nn.Module`` that may contain :class:`LoRALinear` layers.
    """
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in lora_parameters(model):
        parameter.requires_grad_(True)
