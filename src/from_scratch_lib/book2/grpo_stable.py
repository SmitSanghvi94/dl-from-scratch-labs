"""A stabilized GRPO trainer (M9.7: Stabilizing GRPO).

``09_reasoning_rl/m09_07_grpo_stabilization.ipynb`` builds each stage inline, one
health number at a time; this module is the cleaned-up, typed version of the same
trainer, and its public surface is fixed by ``INTERFACES.md``.

The class answers one question per optimizer step: *is this policy update still
healthy?*  It draws a group of rollouts per problem, scores them with a verifier,
turns the rewards into group-relative advantages, and then optimizes the four terms
that keep a longer run from falling apart:

* the **clipped policy objective** from :mod:`from_scratch_lib.book2.grpo`, so a
  single step cannot be rewarded for a large jump in the probability ratio;
* a **Kullback-Leibler penalty** against a frozen reference policy, estimated
  per token by ``exp(delta) - delta - 1`` with ``delta = log p_ref - log p_cur``:
  non-negative for every sample, and length-normalized over active tokens;
* an optional **entropy bonus**, added as ``-entropy_coef * mean_surprisal``, which
  keeps the sampled distribution from collapsing onto one token;
* **global gradient-norm clipping**, the last line of defence against one bad
  minibatch.

``train_step`` returns the nine numbers a dashboard needs — the total loss, reward
and advantage statistics, the mean entropy, the fraction of clipped ratio tokens, the
approximate old-vs-new KL, and the gradient norm it measured — so a training run can
be read instead of guessed at.

Two contracts worth knowing before reading the code:

* the policy is any callable ``(B, T) int64 ids -> (B, T, V) float logits``.  This
  module never touches a tokenizer, a vocabulary, or a ``CLS``-style interface; ids
  and logits are all it needs.
* the verifier is any callable ``(problem, completion_ids, prompt_len) -> float``.
  Decoding tokens back to text, extracting a boxed answer, and adding a format
  reward are therefore the caller's one-liner, not this trainer's business.  That
  keeps the trainer testable with a lambda and usable with a real ``MathVerifier``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from from_scratch_lib.book2.grpo import group_advantages, grpo_loss
from from_scratch_lib.book2.sampling import sample_next_token

__all__ = ["DEFAULT_GRPO_CFG", "GRPOTrainer", "METRIC_KEYS"]

#: The book's starting point for the eight configuration keys.
DEFAULT_GRPO_CFG: dict[str, Any] = {
    "group_size": 4,
    "clip_eps": 0.2,
    "kl_coef": 0.04,
    "temperature": 1.0,
    "top_p": 1.0,
    "max_new_tokens": 256,
    "entropy_coef": 0.0,
    "max_grad_norm": 1.0,
}

#: Exactly the keys ``train_step`` returns, in dashboard order.
METRIC_KEYS: tuple[str, ...] = (
    "loss",
    "reward_mean",
    "reward_std",
    "advantage_mean",
    "advantage_std",
    "entropy",
    "clip_fraction",
    "approx_kl",
    "grad_norm",
)

#: Padding id fed to the policy below a short completion; masked out of every metric.
_PAD_ID = 0


def _as_int(value: object, name: str, *, minimum: int) -> int:
    """Return ``value`` as an int, rejecting booleans, floats and small values."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _as_float(value: object, name: str, *, minimum: float, strict: bool) -> float:
    """Return ``value`` as a float and check its lower bound."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if strict and number <= minimum:
        raise ValueError(f"{name} must be greater than {minimum}, got {value!r}")
    if not strict and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}")
    return number


def _checked_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the eight configuration keys and return them as a plain dict."""
    if not isinstance(cfg, Mapping):
        raise ValueError(f"cfg must be a mapping, got {type(cfg).__name__}")
    missing = sorted(set(DEFAULT_GRPO_CFG) - set(cfg))
    if missing:
        raise ValueError(f"cfg is missing required keys: {missing}")
    unknown = sorted(set(cfg) - set(DEFAULT_GRPO_CFG))
    if unknown:
        raise ValueError(f"cfg has unknown keys: {unknown}")
    checked = {
        "group_size": _as_int(cfg["group_size"], "group_size", minimum=2),
        "clip_eps": _as_float(cfg["clip_eps"], "clip_eps", minimum=0.0, strict=False),
        "kl_coef": _as_float(cfg["kl_coef"], "kl_coef", minimum=0.0, strict=False),
        "temperature": _as_float(cfg["temperature"], "temperature", minimum=0.0, strict=True),
        "top_p": _as_float(cfg["top_p"], "top_p", minimum=0.0, strict=True),
        "max_new_tokens": _as_int(cfg["max_new_tokens"], "max_new_tokens", minimum=1),
        "entropy_coef": _as_float(
            cfg["entropy_coef"], "entropy_coef", minimum=0.0, strict=False
        ),
        "max_grad_norm": _as_float(
            cfg["max_grad_norm"], "max_grad_norm", minimum=0.0, strict=True
        ),
    }
    if checked["top_p"] > 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {cfg['top_p']!r}")
    if checked["clip_eps"] >= 1.0:
        # A half-width of one or more would push the lower clamp bound to zero or
        # below, where no positive ratio can ever be clipped from the left.
        raise ValueError(f"clip_eps must satisfy 0 <= clip_eps < 1, got {cfg['clip_eps']!r}")
    return checked


def _prompt_ids(problem: Mapping[str, Any]) -> list[int]:
    """Return the prompt ids carried by one problem mapping."""
    if not isinstance(problem, Mapping):
        raise ValueError(f"each problem must be a mapping, got {type(problem).__name__}")
    if "prompt_ids" not in problem:
        raise ValueError("each problem needs a 'prompt_ids' entry with the tokenized prompt")
    raw = problem["prompt_ids"]
    if isinstance(raw, torch.Tensor):
        raw = raw.tolist()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"prompt_ids must be a sequence of ints, got {raw!r}")
    ids = []
    for token in raw:
        if isinstance(token, bool) or not isinstance(token, int):
            raise ValueError(f"prompt_ids must hold integers, got {token!r}")
        if token < 0:
            raise ValueError(f"prompt_ids must be non-negative, got {token}")
        ids.append(token)
    if not ids:
        raise ValueError("prompt_ids must contain at least one token")
    return ids


def _eos_token_id(problem: Mapping[str, Any]) -> int | None:
    """Return the optional per-problem end-of-sequence id used while sampling."""
    value = problem.get("eos_token_id")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"eos_token_id must be an integer, got {value!r}")
    return value


class GRPOTrainer:
    """One stabilized GRPO training loop with a nine-number health report.

    Args:
        policy: Callable mapping ``(B, T)`` int64 token ids to ``(B, T, V)`` logits;
            this is the model being trained, and ``optimizer`` must own its
            parameters.
        ref_policy: Frozen copy of the starting policy; the KL penalty measures
            drift away from it.  Its parameters are switched to
            ``requires_grad=False`` and it is put in eval mode here.
        optimizer: A ``torch.optim`` optimizer over ``policy.parameters()``.
        verifier: Callable ``(problem, completion_ids, prompt_len) -> float`` that
            scores one rollout.  ``completion_ids`` is a 1-D int64 tensor holding
            only the generated tokens, and ``prompt_len`` is the number of prompt
            tokens that preceded them.
        cfg: Mapping with the eight keys ``group_size``, ``clip_eps``, ``kl_coef``,
            ``temperature``, ``top_p``, ``max_new_tokens``, ``entropy_coef`` and
            ``max_grad_norm``.  See ``INTERFACES.md`` for the defaults.

    Raises:
        ValueError: if the policy or verifier is unusable, or a configuration value
            is missing, unknown, or outside its valid range.
    """

    def __init__(
        self,
        policy: nn.Module,
        ref_policy: nn.Module,
        optimizer: torch.optim.Optimizer,
        verifier: Callable[[Mapping[str, Any], torch.Tensor, int], float],
        cfg: Mapping[str, Any],
    ) -> None:
        if not isinstance(policy, nn.Module) or not isinstance(ref_policy, nn.Module):
            raise ValueError("policy and ref_policy must both be torch.nn.Module instances")
        if not callable(verifier):
            raise ValueError("verifier must be callable as verifier(problem, ids, prompt_len)")
        if not hasattr(optimizer, "step") or not hasattr(optimizer, "zero_grad"):
            raise ValueError("optimizer must behave like a torch.optim optimizer")
        self.policy = policy
        self.ref_policy = ref_policy
        self.optimizer = optimizer
        self.verifier = verifier
        self.cfg = _checked_cfg(cfg)

        self.ref_policy.eval()
        for parameter in self.ref_policy.parameters():
            parameter.requires_grad_(False)

        first_parameter = next(iter(self.policy.parameters()), None)
        self.device = first_parameter.device if first_parameter is not None else torch.device("cpu")
        self.step_count = 0
        self.history: list[dict[str, float]] = []

    # ------------------------------------------------------------------ helpers
    def _sample_group(
        self, prompt_ids: list[int], eos_token_id: int | None
    ) -> list[list[int]]:
        """Draw one completion per group member, stopping at the problem's eos id."""
        cfg = self.cfg
        rows: list[list[int]] = []
        for _ in range(cfg["group_size"]):
            ids = list(prompt_ids)
            completion: list[int] = []
            for _ in range(cfg["max_new_tokens"]):
                with torch.no_grad():
                    logits = self.policy(torch.tensor([ids], device=self.device))[0, -1]
                token = int(
                    sample_next_token(
                        logits.unsqueeze(0),
                        temperature=cfg["temperature"],
                        top_p=cfg["top_p"],
                    )
                )
                ids.append(token)
                completion.append(token)
                if eos_token_id is not None and token == eos_token_id:
                    break
            rows.append(completion)
        return rows

    def _pad(self, rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Stack ragged completions into ``(G, T)`` ids plus a ``(G, T)`` mask."""
        width = max(len(row) for row in rows)
        ids = torch.full((len(rows), width), _PAD_ID, dtype=torch.long, device=self.device)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for index, row in enumerate(rows):
            length = len(row)
            if length:
                ids[index, :length] = torch.tensor(row, device=self.device)
                mask[index, :length] = True
        return ids, mask

    def _completion_logprobs(
        self, model: nn.Module, prompt_ids: list[int], completions: torch.Tensor
    ) -> torch.Tensor:
        """Teacher-forced log probability of each completion token, ``(G, T)``."""
        prompt = torch.tensor(prompt_ids, device=self.device)
        rows = []
        for row in range(completions.shape[0]):
            ids = torch.cat([prompt, completions[row]]).unsqueeze(0)
            logits = model(ids)[0, len(prompt_ids) - 1 : -1]
            rows.append(
                F.log_softmax(logits, dim=-1)
                .gather(1, completions[row].unsqueeze(-1))
                .squeeze(-1)
            )
        return torch.stack(rows)

    # ------------------------------------------------------------------- public
    def train_step(self, problems: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        """Take one optimizer step over ``problems`` and return the health metrics.

        Every problem contributes its own group; each group is normalized on its own
        rewards, so problems of different difficulty never share an advantage scale.
        The per-problem losses are added into one scalar, ``backward()`` is called
        once, and the gradient norm is clipped before the optimizer step.

        Args:
            problems: Non-empty sequence of mappings.  Each needs ``prompt_ids`` (the
                tokenized prompt) and may add ``eos_token_id`` to stop generation
                early; anything else is forwarded untouched to ``verifier``.

        Returns:
            A ``dict`` with exactly the keys in ``METRIC_KEYS``, all plain floats.
            ``loss`` is the total scalar that was differentiated, including the KL
            penalty and the entropy bonus but *not* the gradient clipping (clipping
            rescales the gradient, never the reported loss).  ``grad_norm`` is the
            global gradient norm measured *before* clipping.

        Raises:
            ValueError: if ``problems`` is empty or a problem carries unusable ids.
        """
        if isinstance(problems, (str, bytes)) or not isinstance(problems, Sequence):
            raise ValueError(f"problems must be a sequence of mappings, got {problems!r}")
        if len(problems) == 0:
            raise ValueError("train_step needs at least one problem")

        cfg = self.cfg
        total_loss = torch.zeros((), device=self.device)
        rewards_seen: list[torch.Tensor] = []
        advantages_seen: list[torch.Tensor] = []
        clip_weighted = 0.0
        kl_weighted = 0.0
        entropy_weighted = 0.0
        active_total = 0

        for problem in problems:
            prompt_ids = _prompt_ids(problem)
            rows = self._sample_group(prompt_ids, _eos_token_id(problem))
            completions, mask = self._pad(rows)
            rewards = torch.tensor(
                [
                    float(
                        self.verifier(
                            problem,
                            torch.tensor(row, device=self.device),
                            len(prompt_ids),
                        )
                    )
                    for row in rows
                ],
                device=self.device,
            )
            advantages = group_advantages(rewards)
            with torch.no_grad():
                old_logprobs = self._completion_logprobs(self.policy, prompt_ids, completions)
                ref_logprobs = self._completion_logprobs(
                    self.ref_policy, prompt_ids, completions
                )
            logprobs = self._completion_logprobs(self.policy, prompt_ids, completions)
            loss, diagnostics = grpo_loss(
                logprobs,
                old_logprobs,
                advantages,
                mask,
                clip_eps=cfg["clip_eps"],
                kl_coef=cfg["kl_coef"],
                ref_logprobs=ref_logprobs,
            )
            # Differentiable twin of the reported entropy: the mean surprisal of the
            # sampled tokens.  Subtracting it rewards a policy that stays uncertain.
            entropy_term = (-logprobs * mask).sum() / mask.sum()
            total_loss = total_loss + loss - cfg["entropy_coef"] * entropy_term

            active = int(mask.sum())
            clip_weighted += diagnostics["clip_fraction"] * active
            kl_weighted += diagnostics["approx_kl"] * active
            entropy_weighted += diagnostics["entropy"] * active
            active_total += active
            rewards_seen.append(rewards.detach())
            advantages_seen.append(advantages.detach())

        self.optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg["max_grad_norm"])
        )
        self.optimizer.step()

        all_rewards = torch.cat(rewards_seen)
        all_advantages = torch.cat(advantages_seen)
        metrics = {
            "loss": float(total_loss.detach()),
            "reward_mean": float(all_rewards.mean()),
            "reward_std": float(all_rewards.std()),
            "advantage_mean": float(all_advantages.mean()),
            "advantage_std": float(all_advantages.std()),
            "entropy": entropy_weighted / active_total,
            "clip_fraction": clip_weighted / active_total,
            "approx_kl": kl_weighted / active_total,
            "grad_norm": grad_norm,
        }
        self.step_count += 1
        self.history.append(dict(metrics))
        return metrics

    def state_dict(self) -> dict[str, Any]:
        """Return a checkpoint of everything needed to resume this trainer.

        The returned mapping holds ``step``, the validated ``config``, detached
        clones of the policy's and the reference policy's parameters, a deep copy of
        the optimizer state, and a copy of the metric ``history``.  Nothing in it
        shares storage with the live trainer, so mutating one cannot corrupt the
        other.
        """
        return {
            "step": self.step_count,
            "config": dict(self.cfg),
            "policy": {
                name: tensor.detach().clone()
                for name, tensor in self.policy.state_dict().items()
            },
            "reference": {
                name: tensor.detach().clone()
                for name, tensor in self.ref_policy.state_dict().items()
            },
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "history": copy.deepcopy(self.history),
        }
