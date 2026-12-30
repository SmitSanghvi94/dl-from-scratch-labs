"""CPU smoke test for ``from_scratch_lib.book2.grpo`` (M9.6)."""

from __future__ import annotations

import math

import pytest
import torch

from from_scratch_lib.book2.grpo import (
    clipped_policy_loss,
    group_advantages,
    grpo_loss,
)

DIAGNOSTIC_KEYS = {"clip_fraction", "approx_kl", "entropy"}


# --------------------------------------------------------------------------- #
# group_advantages
# --------------------------------------------------------------------------- #
def test_group_advantages_matches_the_book_example() -> None:
    advantages = group_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert advantages.shape == (4,)
    assert advantages.dtype == torch.float32
    assert advantages.tolist() == pytest.approx([0.8659, 0.8659, -0.8659, -0.8659], abs=1e-3)


def test_group_advantages_is_a_centred_z_score() -> None:
    rewards = torch.tensor([2.0, -1.0, 3.5, 0.0, 0.5])
    advantages = group_advantages(rewards)
    expected = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
    assert torch.allclose(advantages, expected, atol=1e-6)
    assert float(advantages.sum()) == pytest.approx(0.0, abs=1e-5)
    assert float(advantages.std()) == pytest.approx(1.0, abs=1e-3)


def test_group_advantages_of_a_unanimous_group_is_zero() -> None:
    for value in (0.0, 1.0, -2.5):
        advantages = group_advantages(torch.full((4,), value))
        assert torch.equal(advantages, torch.zeros(4))


def test_group_advantages_accepts_lists_and_integer_rewards() -> None:
    from_list = group_advantages([1, 0, 1, 0])
    from_ints = group_advantages(torch.tensor([1, 0, 1, 0]))
    assert torch.allclose(from_list, from_ints)


def test_group_advantages_is_deterministic() -> None:
    rewards = torch.tensor([1.0, 0.0, 0.0])
    first = group_advantages(rewards)
    second = group_advantages(rewards)
    assert torch.equal(first, second)


def test_group_advantages_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match=r"shape \(G,\)"):
        group_advantages(torch.zeros(2, 2))
    with pytest.raises(ValueError, match="at least two rollouts"):
        group_advantages(torch.tensor([1.0]))
    with pytest.raises(ValueError, match="at least two rollouts"):
        group_advantages(torch.zeros(0))


# --------------------------------------------------------------------------- #
# clipped_policy_loss
# --------------------------------------------------------------------------- #
def test_clipped_policy_loss_at_ratio_one_is_minus_mean_advantage() -> None:
    ratios = torch.ones(2, 3)
    advantages = torch.tensor([[1.0], [-0.5]])
    loss = clipped_policy_loss(ratios, advantages)
    assert loss.shape == ()
    assert float(loss) == pytest.approx(-0.25, abs=1e-6)  # -mean([1, 1, 1, -0.5, -0.5, -0.5])


def test_clipped_policy_loss_is_pessimistic_on_large_ratios() -> None:
    # Positive advantage: the clipped branch is the smaller one, so it wins the min.
    upper = clipped_policy_loss(torch.tensor([1.5, 1.0]), torch.tensor([1.0, 1.0]))
    assert float(upper) == pytest.approx(-(1.2 + 1.0) / 2, abs=1e-6)
    # Negative advantage: penalise the *unclipped* value, which is the smaller one.
    lower = clipped_policy_loss(torch.tensor([1.5]), torch.tensor([-1.0]))
    assert float(lower) == pytest.approx(1.5, abs=1e-6)


def test_clipped_policy_loss_leaves_small_ratios_alone() -> None:
    ratios = torch.tensor([0.95, 1.05])
    advantages = torch.tensor([1.0, 1.0])
    expected = -torch.min(ratios * advantages, torch.clamp(ratios, 0.8, 1.2) * advantages).mean()
    assert torch.allclose(
        clipped_policy_loss(ratios, advantages, clip_eps=0.2), expected, atol=1e-7
    )


def test_clipped_policy_loss_respects_a_wider_clip() -> None:
    ratios = torch.tensor([1.4])
    advantages = torch.tensor([1.0])
    assert float(clipped_policy_loss(ratios, advantages, clip_eps=0.2)) == pytest.approx(-1.2)
    assert float(clipped_policy_loss(ratios, advantages, clip_eps=0.5)) == pytest.approx(-1.4)


def test_clipped_policy_loss_rejects_bad_clip_eps() -> None:
    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="clip_eps"):
            clipped_policy_loss(torch.ones(2), torch.ones(2), clip_eps=bad)


def test_clipped_policy_loss_rejects_unbroadcastable_shapes() -> None:
    with pytest.raises(ValueError, match="must broadcast"):
        clipped_policy_loss(torch.ones(2, 3), torch.ones(4))


def test_clipped_policy_loss_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one entry"):
        clipped_policy_loss(torch.zeros(0), torch.zeros(0))


def test_clipped_policy_loss_is_differentiable() -> None:
    ratios = torch.tensor([1.0, 0.9], requires_grad=True)
    loss = clipped_policy_loss(ratios, torch.tensor([1.0, -1.0]))
    loss.backward()
    assert ratios.grad is not None
    assert not bool(torch.isnan(ratios.grad).any())


# --------------------------------------------------------------------------- #
# grpo_loss
# --------------------------------------------------------------------------- #
def _toy_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three rollouts of three tokens, the last one masked out on the second row."""
    old = torch.tensor([[-0.5, -0.8, -1.1], [-0.9, -0.4, -0.7], [-1.2, -1.0, -0.6]])
    new = old.clone()
    advantages = torch.tensor([1.0, -1.0, 0.0])
    mask = torch.tensor([[True, True, True], [True, True, False], [True, True, True]])
    return new, old, advantages, mask


def test_grpo_loss_first_update_at_ratio_one() -> None:
    logprobs, old, advantages, mask = _toy_inputs()
    loss, diagnostics = grpo_loss(logprobs, old, advantages, mask)
    assert set(diagnostics) == DIAGNOSTIC_KEYS
    # Eight active tokens: row 0 has three, row 1 has two, row 2 has three.
    active_advantages = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0])
    assert float(loss) == pytest.approx(-float(active_advantages.mean()), abs=1e-6)
    assert diagnostics["clip_fraction"] == 0.0
    assert diagnostics["approx_kl"] == pytest.approx(0.0, abs=1e-7)


def test_grpo_loss_entropy_is_mean_negative_logprob() -> None:
    logprobs, old, advantages, mask = _toy_inputs()
    _, diagnostics = grpo_loss(logprobs, old, advantages, mask)
    expected = float((-logprobs.detach() * mask).sum() / mask.sum())
    assert diagnostics["entropy"] == pytest.approx(expected, abs=1e-7)


def test_grpo_loss_ignores_masked_tokens() -> None:
    logprobs, old, advantages, mask = _toy_inputs()
    loss_with_pad, _ = grpo_loss(logprobs, old, advantages, mask)
    # The same three rows with the padded third entry dropped row-wise cannot be
    # represented in a rectangle, so instead poison the padded entry: it must not
    # change the loss.
    poisoned = logprobs.clone()
    poisoned[1, 2] = -50.0
    loss_poisoned, _ = grpo_loss(poisoned, old, advantages, mask)
    assert torch.allclose(loss_with_pad, loss_poisoned)


def test_grpo_loss_clip_fraction_and_kl_on_a_shifted_policy() -> None:
    old = torch.zeros(2, 2)
    logprobs = torch.log(torch.tensor([[1.5, 1.5], [1.0, 1.0]]))
    advantages = torch.tensor([1.0, 1.0])
    mask = torch.ones(2, 2, dtype=torch.bool)
    loss, diagnostics = grpo_loss(logprobs, old, advantages, mask)
    # Two of four tokens sit at ratio 1.5, i.e. outside [0.8, 1.2].
    assert diagnostics["clip_fraction"] == pytest.approx(0.5)
    expected_kl = float((((1.5 - 1.0) - math.log(1.5)) * 2 + 0.0 * 2) / 4)
    assert diagnostics["approx_kl"] == pytest.approx(expected_kl, abs=1e-6)
    assert diagnostics["approx_kl"] > 0.0
    expected_loss = -(1.2 * 2 + 1.0 * 2) / 4
    assert float(loss) == pytest.approx(expected_loss, abs=1e-6)


def test_grpo_loss_ratio_one_with_negative_and_zero_advantages() -> None:
    logprobs = torch.zeros(3, 2)
    advantages = torch.tensor([-1.0, 0.0, 1.0])
    mask = torch.ones(3, 2, dtype=torch.bool)
    loss, diagnostics = grpo_loss(logprobs, logprobs, advantages, mask)
    assert float(loss) == pytest.approx(0.0, abs=1e-7)
    assert diagnostics["clip_fraction"] == 0.0


def test_grpo_loss_zero_advantages_give_zero_loss() -> None:
    logprobs = torch.tensor([[-0.2, -0.4], [-0.6, -0.8]])
    _, advantages, mask = None, torch.zeros(2), torch.ones(2, 2, dtype=torch.bool)
    loss, _ = grpo_loss(logprobs, logprobs - 0.1, advantages, mask)
    assert float(loss) == pytest.approx(0.0, abs=1e-7)


def test_grpo_loss_adds_the_reference_kl_penalty() -> None:
    logprobs, old, advantages, mask = _toy_inputs()
    plain, _ = grpo_loss(logprobs, old, advantages, mask)
    reference = old + 0.3
    penalised, _ = grpo_loss(
        logprobs, old, advantages, mask, kl_coef=0.5, ref_logprobs=reference
    )
    delta = reference - logprobs
    per_token_kl = delta.exp() - delta - 1.0
    expected_penalty = 0.5 * float((per_token_kl * mask).sum() / mask.sum())
    assert expected_penalty > 0.0
    assert float(penalised) == pytest.approx(float(plain) + expected_penalty, abs=1e-6)


def test_grpo_loss_reference_kl_is_minimised_at_the_reference() -> None:
    logprobs = torch.tensor([[-0.4, -0.7]])
    advantages = torch.zeros(1)
    mask = torch.ones(1, 2, dtype=torch.bool)
    loss, _ = grpo_loss(
        logprobs, logprobs, advantages, mask, kl_coef=1.0, ref_logprobs=logprobs.clone()
    )
    assert float(loss) == pytest.approx(0.0, abs=1e-7)


def test_grpo_loss_requires_a_reference_when_the_kl_is_switched_on() -> None:
    logprobs, old, advantages, mask = _toy_inputs()
    with pytest.raises(ValueError, match="needs ref_logprobs"):
        grpo_loss(logprobs, old, advantages, mask, kl_coef=0.1)


def test_grpo_loss_rejects_bad_shapes_and_dtypes() -> None:
    logprobs, old, advantages, mask = _toy_inputs()
    with pytest.raises(ValueError, match=r"shape \(G, T\)"):
        grpo_loss(logprobs[0], old, advantages, mask)
    with pytest.raises(ValueError, match="old_logprobs must match"):
        grpo_loss(logprobs, old[:, :2], advantages, mask)
    with pytest.raises(ValueError, match=r"advantages must have shape"):
        grpo_loss(logprobs, old, advantages[:2], mask)
    with pytest.raises(ValueError, match="mask must be a boolean"):
        grpo_loss(logprobs, old, advantages, mask.to(torch.int64))
    with pytest.raises(ValueError, match="mask must match"):
        grpo_loss(logprobs, old, advantages, mask[:2])
    with pytest.raises(ValueError, match="selects no completion tokens"):
        grpo_loss(logprobs, old, advantages, torch.zeros_like(mask))
    with pytest.raises(ValueError, match="kl_coef must be non-negative"):
        grpo_loss(logprobs, old, advantages, mask, kl_coef=-0.1)


def test_grpo_loss_rejects_mismatched_reference_shape() -> None:
    logprobs, old, advantages, mask = _toy_inputs()
    with pytest.raises(ValueError, match="ref_logprobs must match"):
        grpo_loss(logprobs, old, advantages, mask, kl_coef=0.1, ref_logprobs=old[:2])


def test_grpo_loss_is_differentiable_and_finite() -> None:
    logprobs, old, advantages, mask = _toy_inputs()
    logprobs = logprobs.clone().requires_grad_(True)
    loss, _ = grpo_loss(logprobs, old, advantages, mask)
    loss.backward()
    assert logprobs.grad is not None
    assert not bool(torch.isnan(logprobs.grad).any())


def test_grpo_loss_never_rewards_a_ratio_jump_beyond_the_clip() -> None:
    old = torch.zeros(1, 1)
    advantages = torch.tensor([1.0])
    mask = torch.ones(1, 1, dtype=torch.bool)
    inside, _ = grpo_loss(torch.log(torch.tensor([[1.19]])), old, advantages, mask)
    outside, _ = grpo_loss(torch.log(torch.tensor([[5.0]])), old, advantages, mask)
    # Both sit at or beyond 1.2 after clipping, so the pessimistic branch wins both.
    assert float(inside) == pytest.approx(-1.19, abs=1e-5)
    assert float(outside) == pytest.approx(-1.2, abs=1e-6)
