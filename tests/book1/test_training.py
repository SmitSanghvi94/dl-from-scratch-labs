"""CPU smoke tests for :mod:`from_scratch_lib.book1.training`.

The tests import the module directly (never the notebook) and pin down what the
M7 pretraining lessons depend on: one batch's cross-entropy equals the manual
flattened computation, a loader's loss is the average over its batches, an
evaluation switches dropout off and restores training mode, and the simple loop
follows ``zero_grad -> forward -> backward -> step``, records one loss pair per
evaluation, and prints one sample per epoch.

Everything runs offline on CPU in well under a second.  The model is a two-layer
toy rather than a GPT, because the module's contract is "anything that maps
``(B, T)`` ids to ``(B, T, V)`` logits".
"""

from __future__ import annotations

import inspect
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from from_scratch_lib.book1.training import (
    Tokenizer,
    calc_loss_batch,
    calc_loss_loader,
    evaluate_model,
    train_model_simple,
)

VOCAB_SIZE = 9
CONTEXT = 6
IDS = torch.tensor(
    [
        [0, 1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5, 6],
        [2, 3, 4, 5, 6, 7],
        [3, 4, 5, 6, 7, 8],
        [4, 5, 6, 7, 8, 0],
        [5, 6, 7, 8, 0, 1],
        [6, 7, 8, 0, 1, 2],
        [7, 8, 0, 1, 2, 3],
    ],
    dtype=torch.long,
)
TARGETS = torch.roll(IDS, shifts=-1, dims=1)


class TinyLM(nn.Module):
    """A minimal next-token model: token lookup, optional dropout, linear head."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, emb_dim: int = 4, drop_rate: float = 0.0):
        super().__init__()
        self.context_length = CONTEXT
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.drop = nn.Dropout(drop_rate)
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        return self.out_head(self.drop(self.tok_emb(in_idx)))


class WordTokenizer:
    """Tokenizer stand-in with a fixed encoding and a recognisable decoding."""

    def encode(self, text: str) -> list[int]:
        return [1, 2, 3][: max(1, len(text.split()))]

    def decode(self, token_ids) -> str:
        return "sample: " + " ".join(str(int(token)) for token in token_ids)


def fresh_model(drop_rate: float = 0.0) -> TinyLM:
    torch.manual_seed(123)
    return TinyLM(drop_rate=drop_rate)


def loader(
    inputs: torch.Tensor = IDS,
    targets: torch.Tensor = TARGETS,
    batch_size: int = 2,
    shuffle: bool = False,
) -> DataLoader:
    return DataLoader(TensorDataset(inputs, targets), batch_size=batch_size, shuffle=shuffle)


def test_calc_loss_batch_matches_the_flattened_computation() -> None:
    model = fresh_model()
    inputs, targets = IDS[:2], TARGETS[:2]
    loss = calc_loss_batch(inputs, targets, model, "cpu")
    reference = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
    assert torch.allclose(loss, reference)
    assert loss.dim() == 0
    assert loss.dtype is torch.float32


def test_calc_loss_batch_flows_gradients_backwards() -> None:
    model = fresh_model()
    loss = calc_loss_batch(IDS[:2], TARGETS[:2], model, torch.device("cpu"))
    assert loss.requires_grad
    loss.backward()
    embedding_grad = model.tok_emb.weight.grad
    assert embedding_grad is not None
    assert bool(embedding_grad.abs().sum() > 0)


def test_calc_loss_batch_matches_a_hand_rolled_negative_log_probability() -> None:
    model = fresh_model()
    inputs, targets = IDS[:1], TARGETS[:1]
    logits = model(inputs).flatten(0, 1)
    log_probs = torch.log_softmax(logits, dim=-1)
    chosen = log_probs[torch.arange(targets.numel()), targets.flatten()]
    assert torch.allclose(calc_loss_batch(inputs, targets, model, "cpu"), -chosen.mean())


@pytest.mark.parametrize(
    ("inputs", "targets", "message"),
    [
        (IDS[0], TARGETS[0], "shape"),
        (IDS[:2], TARGETS[:1], "same shape"),
        (IDS[:2], TARGETS[:, :3], "same shape"),
    ],
)
def test_calc_loss_batch_validates_the_batch_shapes(inputs, targets, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        calc_loss_batch(inputs, targets, fresh_model(), "cpu")


def test_calc_loss_batch_rejects_an_unknown_device() -> None:
    with pytest.raises(ValueError, match="device"):
        calc_loss_batch(IDS[:2], TARGETS[:2], fresh_model(), "tpu")


def test_calc_loss_loader_averages_every_batch() -> None:
    model = fresh_model()
    data_loader = loader()
    losses = [
        calc_loss_batch(inputs, targets, model, "cpu").item()
        for inputs, targets in data_loader
    ]
    assert math.isclose(
        calc_loss_loader(data_loader, model, "cpu"), sum(losses) / len(losses)
    )


def test_calc_loss_loader_respects_num_batches_and_clamps_extra_ones() -> None:
    model = fresh_model()
    data_loader = loader()
    first_two = [loss.item() for loss in (
        calc_loss_batch(IDS[:2], TARGETS[:2], model, "cpu"),
        calc_loss_batch(IDS[2:4], TARGETS[2:4], model, "cpu"),
    )]
    with_two = calc_loss_loader(data_loader, model, "cpu", num_batches=2)
    with_everything = calc_loss_loader(data_loader, model, "cpu", num_batches=99)
    assert math.isclose(with_two, sum(first_two) / 2)
    assert math.isclose(with_everything, calc_loss_loader(data_loader, model, "cpu"))


def test_calc_loss_loader_of_an_empty_loader_is_nan() -> None:
    empty = DataLoader(TensorDataset(IDS[:0], TARGETS[:0]), batch_size=2)
    assert math.isnan(calc_loss_loader(empty, fresh_model(), "cpu"))


@pytest.mark.parametrize("num_batches", [0, -1])
def test_calc_loss_loader_rejects_a_non_positive_batch_count(num_batches: int) -> None:
    with pytest.raises(ValueError, match="num_batches"):
        calc_loss_loader(loader(), fresh_model(), "cpu", num_batches=num_batches)


def test_calc_loss_loader_tracks_no_gradients() -> None:
    model = fresh_model()
    calc_loss_loader(loader(), model, "cpu", num_batches=1)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_evaluate_model_returns_two_floats_and_restores_training_mode() -> None:
    model = fresh_model()
    model.train()
    train_loss, val_loss = evaluate_model(model, loader(), loader(), "cpu", eval_iter=1)
    assert isinstance(train_loss, float)
    assert isinstance(val_loss, float)
    assert model.training


def test_evaluate_model_turns_dropout_off() -> None:
    model = fresh_model(drop_rate=0.9)
    first_train, first_val = evaluate_model(model, loader(), loader(), "cpu", eval_iter=1)
    second_train, second_val = evaluate_model(model, loader(), loader(), "cpu", eval_iter=1)
    assert first_train == second_train
    assert first_val == second_val
    model.train()
    train_mode_once = calc_loss_loader(loader(), model, "cpu", num_batches=1)
    train_mode_twice = calc_loss_loader(loader(), model, "cpu", num_batches=1)
    assert train_mode_once != train_mode_twice


@pytest.mark.parametrize("eval_iter", [0, -2])
def test_evaluate_model_rejects_a_non_positive_eval_iter(eval_iter: int) -> None:
    with pytest.raises(ValueError, match="eval_iter"):
        evaluate_model(fresh_model(), loader(), loader(), "cpu", eval_iter=eval_iter)


def _run_loop(
    epochs: int = 4,
    eval_freq: int = 1,
    eval_iter: int = 1,
    max_new_tokens: int = 2,
    drop_rate: float = 0.0,
) -> tuple[list[float], list[float], TinyLM]:
    model = fresh_model(drop_rate=drop_rate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    train_losses, val_losses = train_model_simple(
        model,
        loader(shuffle=False),
        loader(),
        optimizer,
        "cpu",
        num_epochs=epochs,
        eval_freq=eval_freq,
        eval_iter=eval_iter,
        start_context="the river",
        tokenizer=WordTokenizer(),
        max_new_tokens=max_new_tokens,
    )
    return train_losses, val_losses, model


def test_train_model_simple_reduces_the_training_loss() -> None:
    train_losses, val_losses, model = _run_loop(epochs=6, eval_freq=4, eval_iter=1)
    assert len(train_losses) == len(val_losses) == 6
    assert all(isinstance(loss, float) for loss in train_losses + val_losses)
    assert train_losses[-1] < train_losses[0]
    assert val_losses[-1] < val_losses[0]


def test_train_model_simple_steps_the_optimizer() -> None:
    before = fresh_model()
    assert all(not parameter.requires_grad or parameter.grad is None for parameter in before.parameters())
    _, _, trained = _run_loop(epochs=2, eval_freq=5, eval_iter=1)
    assert not torch.equal(trained.tok_emb.weight, before.tok_emb.weight)


def test_train_model_simple_records_one_pair_per_evaluation() -> None:
    # 4 batches per epoch, 2 epochs = 8 updates; evaluation at updates 0 and 4.
    train_losses, val_losses, _ = _run_loop(epochs=2, eval_freq=4, eval_iter=1)
    assert len(train_losses) == len(val_losses) == 2


def test_train_model_simple_prints_one_line_per_evaluation_and_sample(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _run_loop(epochs=2, eval_freq=4, eval_iter=1)
    out = capsys.readouterr().out
    assert out.count("Ep ") == 2
    assert "Ep 1 (Step 000000): Train loss" in out
    assert "Ep 2 (Step 000004): Train loss" in out
    assert out.count("sample: ") == 2


def test_train_model_simple_is_deterministic() -> None:
    first_train, first_val, _ = _run_loop(epochs=2, eval_freq=2, eval_iter=1)
    second_train, second_val, _ = _run_loop(epochs=2, eval_freq=2, eval_iter=1)
    assert first_train == second_train
    assert first_val == second_val


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("num_epochs", 0),
        ("num_epochs", -1),
        ("eval_freq", 0),
        ("eval_iter", 0),
        ("max_new_tokens", -1),
    ],
)
def test_train_model_simple_validates_its_arguments(keyword: str, value: int) -> None:
    arguments = {
        "num_epochs": 1,
        "eval_freq": 1,
        "eval_iter": 1,
        "max_new_tokens": 1,
        keyword: value,
    }
    with pytest.raises(ValueError, match=keyword):
        train_model_simple(
            fresh_model(),
            loader(),
            loader(),
            torch.optim.AdamW(fresh_model().parameters(), lr=1e-2),
            "cpu",
            start_context="the river",
            tokenizer=WordTokenizer(),
            **arguments,
        )


def test_train_model_simple_uses_a_model_without_context_length() -> None:
    class TableOnlyLM(TinyLM):
        def __init__(self) -> None:
            super().__init__()
            del self.context_length
            self.pos_emb = nn.Embedding(CONTEXT, 4)

    model = TableOnlyLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    train_losses, _ = train_model_simple(
        model,
        loader(),
        loader(),
        optimizer,
        "cpu",
        num_epochs=1,
        eval_freq=4,
        eval_iter=1,
        start_context="the river",
        tokenizer=WordTokenizer(),
        max_new_tokens=1,
    )
    assert len(train_losses) == 1


def test_word_tokenizer_satisfies_the_protocol() -> None:
    assert isinstance(WordTokenizer(), Tokenizer)
    assert not isinstance(object(), Tokenizer)


def test_signatures_match_the_interface() -> None:
    assert list(inspect.signature(calc_loss_batch).parameters) == [
        "input_batch",
        "target_batch",
        "model",
        "device",
    ]
    assert list(inspect.signature(calc_loss_loader).parameters) == [
        "data_loader",
        "model",
        "device",
        "num_batches",
    ]
    assert inspect.signature(calc_loss_loader).parameters["num_batches"].default is None
    assert list(inspect.signature(evaluate_model).parameters) == [
        "model",
        "train_loader",
        "val_loader",
        "device",
        "eval_iter",
    ]
    train_signature = inspect.signature(train_model_simple)
    assert list(train_signature.parameters) == [
        "model",
        "train_loader",
        "val_loader",
        "optimizer",
        "device",
        "num_epochs",
        "eval_freq",
        "eval_iter",
        "start_context",
        "tokenizer",
        "max_new_tokens",
    ]
    assert train_signature.parameters["max_new_tokens"].default == 50
