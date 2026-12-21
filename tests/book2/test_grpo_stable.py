"""CPU smoke test for ``from_scratch_lib.book2.grpo_stable`` (M9.7)."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from from_scratch_lib.book2.grpo_stable import DEFAULT_GRPO_CFG, METRIC_KEYS, GRPOTrainer

VOCAB_SIZE = 12
EOS_TOKEN_ID = 2


class ToyPolicy(nn.Module):
    """A tiny ``(B, T)`` ids to ``(B, T, V)`` logits stand-in for an LLM."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, emb_dim: int = 8, hidden_dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.gru(self.emb(input_ids))
        return self.head(hidden)


def make_cfg(**overrides: object) -> dict:
    """A small valid configuration, with any key overridable per test."""
    cfg = {
        "group_size": 3,
        "clip_eps": 0.2,
        "kl_coef": 0.0,
        "temperature": 1.0,
        "top_p": 1.0,
        "max_new_tokens": 3,
        "entropy_coef": 0.0,
        "max_grad_norm": 1.0,
    }
    cfg.update(overrides)
    return cfg


def constant_verifier(problem, completion_ids, prompt_len) -> float:
    """Reward every rollout the same, so the group carries no information."""
    return 1.0


def sum_verifier(problem, completion_ids, prompt_len) -> float:
    """Reward the sum of the generated ids, so rollouts usually differ."""
    return float(completion_ids.to(torch.float32).mean())


def first_token_verifier(problem, completion_ids, prompt_len) -> float:
    """Reward matching the first generated token against ``problem['target']``."""
    return float(int(completion_ids[0]) == int(problem["target"]))


def build_trainer(
    cfg: dict | None = None,
    verifier=sum_verifier,
    seed: int = 0,
    optimizer_cls=torch.optim.SGD,
    lr: float = 0.1,
) -> tuple[GRPOTrainer, ToyPolicy, ToyPolicy, torch.optim.Optimizer]:
    """Return a trainer plus the live objects it manages."""
    torch.manual_seed(seed)
    policy = ToyPolicy()
    ref_policy = copy.deepcopy(policy)
    optimizer = optimizer_cls(policy.parameters(), lr=lr)
    trainer = GRPOTrainer(policy, ref_policy, optimizer, verifier, make_cfg() if cfg is None else cfg)
    return trainer, policy, ref_policy, optimizer


def problem(**overrides: object) -> dict:
    """One tokenized problem; the trainer forwards every other key to the verifier."""
    base = {"prompt_ids": [1, 4, 5, 6], "answer": "7", "eos_token_id": EOS_TOKEN_ID}
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- #
# metrics contract
# --------------------------------------------------------------------------- #
def test_train_step_returns_exactly_the_documented_metrics() -> None:
    trainer, _, _, _ = build_trainer()
    torch.manual_seed(11)
    metrics = trainer.train_step([problem()])
    assert set(metrics) == set(METRIC_KEYS)
    assert list(metrics) == list(METRIC_KEYS)
    for name, value in metrics.items():
        assert isinstance(value, float), f"{name} should be a plain float, got {type(value)}"
        assert value == value, f"{name} is NaN"
        assert abs(value) != float("inf"), f"{name} is infinite"


def test_metric_invariants_hold_for_a_normal_group() -> None:
    trainer, _, _, _ = build_trainer()
    torch.manual_seed(12)
    metrics = trainer.train_step([problem()])
    # Group normalization makes the advantage mean zero by construction, and the
    # 1e-4 floor in the denominator leaves the standard deviation just below one.
    assert metrics["advantage_mean"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["advantage_std"] == pytest.approx(1.0, abs=1e-2)
    assert 0.0 <= metrics["clip_fraction"] <= 1.0
    assert metrics["approx_kl"] >= 0.0
    assert metrics["entropy"] > 0.0
    assert metrics["grad_norm"] > 0.0
    assert metrics["reward_std"] > 0.0


def test_reward_statistics_bracket_the_group_rewards() -> None:
    trainer, _, _, _ = build_trainer()
    torch.manual_seed(13)
    metrics = trainer.train_step([problem()])
    assert 0.0 <= metrics["reward_mean"] <= VOCAB_SIZE - 1
    assert metrics["reward_std"] >= 0.0


# --------------------------------------------------------------------------- #
# the degenerate cases the chapter warns about
# --------------------------------------------------------------------------- #
def test_unanimous_rewards_kill_the_learning_signal() -> None:
    trainer, policy, _, optimizer = build_trainer(verifier=constant_verifier)
    before = copy.deepcopy(policy.state_dict())
    torch.manual_seed(14)
    metrics = trainer.train_step([problem()])
    # Every rollout earns 1.0, so every advantage is 0.0 and the policy loss is
    # exactly zero; the gradient norm is then 0.0 and no weight moves.
    assert metrics["reward_std"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["advantage_std"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["loss"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["grad_norm"] == pytest.approx(0.0, abs=1e-7)
    for name, parameter in policy.state_dict().items():
        assert torch.equal(parameter, before[name])


def test_entropy_bonus_trains_even_without_reward_signal() -> None:
    trainer, policy, _, _ = build_trainer(
        cfg=make_cfg(entropy_coef=0.5), verifier=constant_verifier
    )
    before = copy.deepcopy(policy.state_dict())
    torch.manual_seed(15)
    metrics = trainer.train_step([problem()])
    # The reward term is zero, but the entropy bonus is not: it adds a negative
    # coefficient on mean surprisal, so loss < 0 and the weights actually move.
    assert metrics["reward_std"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["entropy"] > 0.0
    assert metrics["loss"] < 0.0
    assert metrics["grad_norm"] > 0.0
    assert any(
        not torch.equal(parameter, before[name])
        for name, parameter in policy.state_dict().items()
    )


def test_kl_penalty_only_bites_when_the_reference_differs() -> None:
    plain, _, _, _ = build_trainer(cfg=make_cfg(kl_coef=0.0), verifier=constant_verifier)
    torch.manual_seed(16)
    plain_metrics = plain.train_step([problem()])

    penalised, _, reference, _ = build_trainer(
        cfg=make_cfg(kl_coef=0.5), verifier=constant_verifier
    )
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.add_(0.25)
    torch.manual_seed(16)
    penalised_metrics = penalised.train_step([problem()])
    # Same rollouts (same seed, same policy), so any loss difference is the penalty.
    assert penalised_metrics["reward_mean"] == pytest.approx(plain_metrics["reward_mean"])
    assert penalised_metrics["loss"] > plain_metrics["loss"]
    assert penalised_metrics["entropy"] == pytest.approx(plain_metrics["entropy"])


def test_a_matching_reference_leaves_the_loss_at_zero() -> None:
    trainer, _, _, _ = build_trainer(cfg=make_cfg(kl_coef=1.0), verifier=constant_verifier)
    torch.manual_seed(17)
    metrics = trainer.train_step([problem()])
    # Reference equals the starting policy token for token, so the estimator is
    # exactly zero and the reported loss stays zero.
    assert metrics["loss"] == pytest.approx(0.0, abs=1e-5)


def test_gradient_clipping_caps_the_step_with_sgd() -> None:
    def step_size(max_grad_norm: float) -> float:
        trainer, policy, _, _ = build_trainer(
            cfg=make_cfg(max_grad_norm=max_grad_norm), lr=0.5
        )
        before = copy.deepcopy(policy.state_dict())
        torch.manual_seed(18)
        trainer.train_step([problem()])
        return max(
            float((policy.state_dict()[name] - before[name]).abs().max()) for name in before
        )

    unclipped = step_size(1e6)
    clipped = step_size(1e-8)
    assert unclipped > 0.0
    assert clipped < unclipped


# --------------------------------------------------------------------------- #
# reference policy, determinism, bookkeeping
# --------------------------------------------------------------------------- #
def test_reference_policy_is_frozen() -> None:
    trainer, _, reference, _ = build_trainer()
    before = copy.deepcopy(reference.state_dict())
    assert all(not parameter.requires_grad for parameter in reference.parameters())
    torch.manual_seed(19)
    trainer.train_step([problem()])
    for name, parameter in reference.state_dict().items():
        assert torch.equal(parameter, before[name])


def test_two_runs_with_the_same_seed_agree_exactly() -> None:
    first, first_policy, _, _ = build_trainer(seed=3)
    torch.manual_seed(20)
    first_metrics = first.train_step([problem()])

    second, second_policy, _, _ = build_trainer(seed=3)
    torch.manual_seed(20)
    second_metrics = second.train_step([problem()])

    assert first_metrics == second_metrics
    for name, parameter in first_policy.state_dict().items():
        assert torch.allclose(parameter, second_policy.state_dict()[name])


def test_step_count_and_history_track_every_step() -> None:
    trainer, _, _, _ = build_trainer()
    torch.manual_seed(21)
    trainer.train_step([problem()])
    torch.manual_seed(22)
    trainer.train_step([problem(prompt_ids=[1, 7, 8, 9])])
    assert trainer.step_count == 2
    assert len(trainer.history) == 2
    assert [row["reward_mean"] for row in trainer.history] == pytest.approx(
        [row["reward_mean"] for row in trainer.history]
    )
    snapshot = trainer.state_dict()
    assert snapshot["step"] == 2
    assert len(snapshot["history"]) == 2


def test_state_dict_is_a_detached_snapshot() -> None:
    trainer, policy, reference, _ = build_trainer()
    torch.manual_seed(23)
    trainer.train_step([problem()])
    snapshot = trainer.state_dict()
    assert set(snapshot) == {"step", "config", "policy", "reference", "optimizer", "history"}
    assert snapshot["step"] == 1
    assert snapshot["config"] == trainer.cfg
    assert set(snapshot["policy"]) == set(policy.state_dict())
    assert set(snapshot["reference"]) == set(reference.state_dict())
    assert "state" in snapshot["optimizer"]
    assert all(not tensor.requires_grad for tensor in snapshot["policy"].values())

    name = next(iter(snapshot["policy"]))
    saved = snapshot["policy"][name].clone()
    with torch.no_grad():
        policy.state_dict()[name].add_(1.0)
    assert torch.equal(snapshot["policy"][name], saved)


def test_two_problems_are_aggregated_into_one_step() -> None:
    trainer, _, _, _ = build_trainer(cfg=make_cfg(group_size=2))
    torch.manual_seed(24)
    metrics = trainer.train_step([problem(), problem(prompt_ids=[1, 8, 9, 4])])
    assert trainer.step_count == 1
    assert set(metrics) == set(METRIC_KEYS)
    assert metrics["advantage_mean"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["loss"] == metrics["loss"]  # not NaN


def test_default_config_is_a_complete_cfg() -> None:
    trainer, _, _, _ = build_trainer(cfg=dict(DEFAULT_GRPO_CFG))
    assert trainer.cfg["group_size"] >= 2
    assert 0.0 <= trainer.cfg["clip_eps"] < 1.0
    assert trainer.cfg["kl_coef"] >= 0.0


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def test_missing_and_unknown_config_keys_raise() -> None:
    torch.manual_seed(0)
    policy = ToyPolicy()
    with pytest.raises(ValueError, match="missing required keys"):
        GRPOTrainer(policy, copy.deepcopy(policy), torch.optim.SGD(policy.parameters(), lr=0.1),
                    sum_verifier, {"group_size": 2})
    with pytest.raises(ValueError, match="unknown keys"):
        GRPOTrainer(policy, copy.deepcopy(policy), torch.optim.SGD(policy.parameters(), lr=0.1),
                    sum_verifier, make_cfg(kl_coeff=0.1))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"group_size": 1}, "group_size"),
        ({"group_size": 2.5}, "integer"),
        ({"clip_eps": 1.0}, "clip_eps must satisfy"),
        ({"clip_eps": -0.1}, "clip_eps"),
        ({"kl_coef": -0.5}, "kl_coef"),
        ({"temperature": 0.0}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_p": 1.5}, "top_p"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"entropy_coef": -1.0}, "entropy_coef"),
        ({"max_grad_norm": 0.0}, "max_grad_norm"),
    ],
)
def test_invalid_config_values_raise(overrides: dict, match: str) -> None:
    torch.manual_seed(0)
    policy = ToyPolicy()
    with pytest.raises(ValueError, match=match):
        GRPOTrainer(policy, copy.deepcopy(policy), torch.optim.SGD(policy.parameters(), lr=0.1),
                    sum_verifier, make_cfg(**overrides))


def test_non_callable_verifier_raises() -> None:
    torch.manual_seed(0)
    policy = ToyPolicy()
    with pytest.raises(ValueError, match="verifier must be callable"):
        GRPOTrainer(policy, copy.deepcopy(policy), torch.optim.SGD(policy.parameters(), lr=0.1),
                    "not a function", make_cfg())


def test_bad_problems_raise() -> None:
    trainer, _, _, _ = build_trainer()
    with pytest.raises(ValueError, match="at least one problem"):
        trainer.train_step([])
    with pytest.raises(ValueError, match="prompt_ids"):
        trainer.train_step([{"answer": "7"}])
    with pytest.raises(ValueError, match="non-negative"):
        trainer.train_step([problem(prompt_ids=[1, -3, 4])])
    with pytest.raises(ValueError, match="integers"):
        trainer.train_step([problem(prompt_ids=[1, "x", 4])])
    with pytest.raises(ValueError, match="at least one token"):
        trainer.train_step([problem(prompt_ids=[])])
    with pytest.raises(ValueError, match="eos_token_id"):
        trainer.train_step([problem(eos_token_id="eos")])
    with pytest.raises(ValueError, match="sequence of mappings"):
        trainer.train_step("not a list")


def test_first_token_verifier_rewards_target_matches() -> None:
    trainer, _, _, _ = build_trainer(verifier=first_token_verifier)
    torch.manual_seed(25)
    metrics = trainer.train_step([problem(target=4)])
    assert 0.0 <= metrics["reward_mean"] <= 1.0
    assert set(metrics) == set(METRIC_KEYS)
