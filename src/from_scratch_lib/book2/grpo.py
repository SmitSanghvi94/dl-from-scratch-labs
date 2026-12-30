"""Group Relative Policy Optimization (GRPO) for M9.6: RLVR with verifiable rewards.

``09_reasoning_rl/m09_06_grpo.ipynb`` builds every piece below inline, one arithmetic
step at a time; this module is the cleaned-up, typed version of the same code, and its
public surface is fixed by ``INTERFACES.md``:

* ``group_advantages(rewards)`` turns one reward per rollout into a *group-relative*
  score: how much better or worse than the other rollouts of the same prompt this
  one did.  The result is a z-score, so a group of identical rewards yields all-zero
  advantages and therefore no gradient.
* ``clipped_policy_loss(ratios, advantages, clip_eps)`` is the pessimistic PPO-style
  objective on probability ratios: it follows a ratio only as far as ``1 ± clip_eps``
  and otherwise stops moving, which keeps one update from walking the policy too far.
* ``grpo_loss(logprobs, old_logprobs, advantages, mask, ...)`` combines the ratios,
  the advantages, a token mask, and an optional Kullback-Leibler penalty against a
  reference policy into the scalar that a training loop calls ``.backward()`` on.

One deliberate modelling choice: the policy gradient objective is *maximized* in the
usual derivation (raise the log probability of above-average rollouts), while PyTorch
optimizers *minimize*.  Every loss here therefore carries a leading minus sign, and
the returned dict reports the optimization diagnostics — the fraction of active
tokens whose ratio was clipped, a non-negative approximate KL between the old and the
new policy, and the mean per-token entropy of the sampled policy.
"""

from __future__ import annotations

import torch

__all__ = ["group_advantages", "clipped_policy_loss", "grpo_loss"]

#: Floor added under the group standard deviation, exactly as in the book's formula.
_STD_EPS = 1e-4


def _as_float_tensor(values: object, *, name: str) -> torch.Tensor:
    """Return ``values`` as a floating-point tensor, keeping its device."""
    try:
        tensor = torch.as_tensor(values)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must be tensor-like, got {values!r}") from exc
    if tensor.is_complex():
        raise ValueError(f"{name} must be real-valued, got dtype {tensor.dtype}")
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.float32)
    return tensor


def _check_clip_eps(clip_eps: float) -> float:
    """Validate the clipping half-width and return it as a float."""
    eps = float(clip_eps)
    if not 0.0 <= eps < 1.0:
        raise ValueError(f"clip_eps must satisfy 0 <= clip_eps < 1, got {clip_eps!r}")
    return eps


def group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Return the ``(G,)`` group-relative advantage of each rollout.

    With ``G`` rollouts sampled for one prompt, a raw reward says how good a rollout
    is in absolute terms; an advantage says how good it is *compared with its
    siblings*.  The transform is a z-score:

    .. math::  A_i = (r_i - mean(r)) / (std(r) + 1e-4)

    The tiny constant keeps the division finite when the group happens to be
    unanimous.  In that case the numerator is also zero, so every advantage is
    ``0.0`` and the policy-gradient loss has no gradient — the desired behaviour,
    because a group with no spread contains no information about which rollout to
    prefer.

    Args:
        rewards: ``(G,)`` rewards for the rollouts of a single prompt, ``G >= 2``.

    Returns:
        A ``(G,)`` ``float32`` tensor on the same device as ``rewards``.

    Raises:
        ValueError: if ``rewards`` is not 1-D or holds fewer than two rollouts.
    """
    tensor = _as_float_tensor(rewards, name="rewards")
    if tensor.ndim != 1:
        raise ValueError(
            f"rewards must have shape (G,), one value per rollout, got shape "
            f"{tuple(tensor.shape)}"
        )
    if tensor.numel() < 2:
        raise ValueError(
            "group_advantages needs at least two rollouts to compare, got "
            f"G={tensor.numel()}; torch.std of a single value is nan"
        )
    return (tensor - tensor.mean()) / (tensor.std() + _STD_EPS)


def clipped_policy_loss(
    ratios: torch.Tensor, advantages: torch.Tensor, clip_eps: float = 0.2
) -> torch.Tensor:
    """Return the negative clipped surrogate objective, a 0-dim tensor.

    For every active token the surrogate is

    .. math::  min( ratio * A,  clip(ratio, 1 - eps, 1 + eps) * A )

    and the loss is its mean with a minus sign.  When the advantage is positive the
    clip caps the reward for pushing a token's probability up by more than
    ``1 + eps``; when the advantage is negative it caps how far the probability is
    pushed down.  In both cases ``torch.min`` keeps the *pessimistic* of the two
    branches, so a single update cannot be rewarded for a large, risky jump.

    Args:
        ratios: New-policy to old-policy probability ratios, any shape.
        advantages: Group advantages, broadcastable against ``ratios``.
        clip_eps: Clipping half-width in ``[0, 1)``; ``0.2`` means ``[0.8, 1.2]``.

    Returns:
        A 0-dim tensor: the mean of the per-entry losses, negated.

    Raises:
        ValueError: if ``clip_eps`` is outside ``[0, 1)`` or the shapes do not
            broadcast.
    """
    eps = _check_clip_eps(clip_eps)
    ratio_tensor = _as_float_tensor(ratios, name="ratios")
    advantage_tensor = _as_float_tensor(advantages, name="advantages")
    if ratio_tensor.numel() == 0:
        raise ValueError("ratios must contain at least one entry")
    try:
        unclipped = ratio_tensor * advantage_tensor
        clipped = torch.clamp(ratio_tensor, 1.0 - eps, 1.0 + eps) * advantage_tensor
    except RuntimeError as exc:
        raise ValueError(
            "ratios and advantages must broadcast, got shapes "
            f"{tuple(ratio_tensor.shape)} and {tuple(advantage_tensor.shape)}"
        ) from exc
    return -torch.min(unclipped, clipped).mean()


def grpo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.0,
    ref_logprobs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Return the masked GRPO loss and its optimization diagnostics.

    ``logprobs`` and ``old_logprobs`` are ``(G, T)`` log probabilities of the
    *sampled* tokens under the policy being updated and under the policy that
    produced the rollouts.  Their exponential difference is the ratio; the first
    update after sampling has identical tensors, so every ratio is exactly ``1``.
    ``mask`` is ``(G, T)`` and is ``True`` only for real completion tokens, which is
    what makes variable-length rollouts comparable: padding contributes nothing to
    the loss, the clip fraction, the KL estimate, or the entropy estimate.

    The returned dictionary has three keys:

    * ``clip_fraction`` — fraction of active tokens whose ratio fell outside
      ``[1 - clip_eps, 1 + clip_eps]``.
    * ``approx_kl`` — the non-negative ``(ratio - 1) - log(ratio)`` estimator of
      ``KL(old || new)``, averaged over active tokens.
    * ``entropy`` — the mean per-token entropy of the sampling policy, estimated as
      the average negative log probability of the sampled tokens (the Monte-Carlo
      estimator that is exact in expectation under on-policy sampling).

    Args:
        logprobs: ``(G, T)`` log probabilities under the policy being trained.
        old_logprobs: ``(G, T)`` log probabilities recorded when the rollouts were
            sampled.  Must not require grad; it is treated as a constant.
        advantages: ``(G,)`` group-relative advantages, one per rollout.
        mask: ``(G, T)`` boolean mask; ``True`` marks a real completion token.
        clip_eps: Clipping half-width in ``[0, 1)``.
        kl_coef: Weight of the optional reference-policy penalty; ``0.0`` disables it.
        ref_logprobs: ``(G, T)`` log probabilities under the frozen reference
            policy; required when ``kl_coef > 0``.

    Returns:
        ``(loss, diagnostics)`` where ``loss`` is a differentiable 0-dim tensor and
        ``diagnostics`` is a ``dict`` of Python floats.

    Raises:
        ValueError: for unusable shapes, dtypes, an empty mask, an out-of-range
            ``clip_eps`` or ``kl_coef``, or a missing reference when ``kl_coef > 0``.
    """
    eps = _check_clip_eps(clip_eps)
    coef = float(kl_coef)
    if coef < 0.0:
        raise ValueError(f"kl_coef must be non-negative, got {kl_coef!r}")

    current = _as_float_tensor(logprobs, name="logprobs")
    old = _as_float_tensor(old_logprobs, name="old_logprobs")
    if current.ndim != 2:
        raise ValueError(
            f"logprobs must have shape (G, T), got shape {tuple(current.shape)}"
        )
    if old.shape != current.shape:
        raise ValueError(
            "old_logprobs must match logprobs, got shapes "
            f"{tuple(old.shape)} and {tuple(current.shape)}"
        )
    advantage_tensor = _as_float_tensor(advantages, name="advantages")
    if advantage_tensor.shape != (current.shape[0],):
        raise ValueError(
            f"advantages must have shape (G,) = ({current.shape[0]},), got shape "
            f"{tuple(advantage_tensor.shape)}"
        )
    if mask.dtype != torch.bool:
        raise ValueError(f"mask must be a boolean tensor, got dtype {mask.dtype}")
    if mask.shape != current.shape:
        raise ValueError(
            f"mask must match logprobs, got shapes {tuple(mask.shape)} and "
            f"{tuple(current.shape)}"
        )
    active = int(mask.sum())
    if active == 0:
        raise ValueError("mask selects no completion tokens; every rollout is padding")

    log_ratio = current - old.detach()
    ratios = log_ratio.exp()
    advantage_column = advantage_tensor[:, None]
    unclipped = ratios * advantage_column
    clipped = torch.clamp(ratios, 1.0 - eps, 1.0 + eps) * advantage_column
    per_token = -torch.min(unclipped, clipped)
    loss = (per_token * mask).sum() / active

    clipped_outside = (ratios < 1.0 - eps) | (ratios > 1.0 + eps)
    clip_fraction = (clipped_outside & mask).sum().to(torch.float32) / active
    approx_kl = (((ratios - 1.0) - log_ratio) * mask).sum() / active
    entropy = (-current.detach() * mask).sum() / active

    if coef > 0.0:
        if ref_logprobs is None:
            raise ValueError("kl_coef > 0 needs ref_logprobs from a frozen reference policy")
        reference = _as_float_tensor(ref_logprobs, name="ref_logprobs")
        if reference.shape != current.shape:
            raise ValueError(
                "ref_logprobs must match logprobs, got shapes "
                f"{tuple(reference.shape)} and {tuple(current.shape)}"
            )
        ref_delta = reference.detach() - current
        per_token_kl = ref_delta.exp() - ref_delta - 1.0
        loss = loss + coef * ((per_token_kl * mask).sum() / active)

    diagnostics = {
        "clip_fraction": float(clip_fraction.detach()),
        "approx_kl": float(approx_kl.detach()),
        "entropy": float(entropy.detach()),
    }
    return loss, diagnostics
