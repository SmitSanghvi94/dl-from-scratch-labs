"""CPU smoke tests for :mod:`from_scratch_lib.book1.classification`.

These tests import the module itself (never the notebook) and pin down the
contract ``INTERFACES.md`` promises: a CSV-backed dataset that encodes ``ham``/
``spam`` as ``0``/``1`` and returns rectangular padded id tensors, and an
output-head swap that freezes the pretrained backbone while leaving exactly the
new classifier trainable.

Everything runs offline on CPU in well under a second.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from from_scratch_lib.book1.classification import (
    DEFAULT_PAD_TOKEN_ID,
    LABEL_TO_ID,
    SpamDataset,
    replace_output_head,
)
from from_scratch_lib.book1.gpt import GPTModel, count_parameters

VOCAB = 40
CONTEXT = 12
EMB_DIM = 8
HEADS = 2
LAYERS = 2

#: A word-level tokenizer with a fixed dictionary: enough to encode the fixtures.
WORD_IDS: dict[str, int] = {
    "win": 2, "cash": 3, "prize": 4, "claim": 5,
    "dinner": 6, "tonight": 7, "meeting": 8, "noon": 9,
    "the": 10, "a": 11, "later": 12,
}


class WordTokenizer:
    """Minimal ``encode``-only tokenizer, the interface the dataset relies on."""

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        self.vocab = dict(WORD_IDS if vocab is None else vocab)

    def encode(self, text: str) -> list[int]:
        """Map whitespace-separated words to ids, unknown words to id 0."""
        return [self.vocab.get(word, 0) for word in text.split()]


def write_csv(path: Path, rows: list[tuple[str, str]]) -> Path:
    """Write a ``label``/``text`` CSV and return its path."""
    pd.DataFrame(rows, columns=["label", "text"]).to_csv(path, index=False)
    return path


@pytest.fixture
def csv_file(tmp_path: Path) -> Path:
    """A four-row balanced fixture: two spams and two hams, varying lengths."""
    return write_csv(
        tmp_path / "messages.csv",
        [
            ("spam", "win cash prize claim"),
            ("ham", "dinner tonight the meeting noon later"),
            ("spam", "the win cash claim"),
            ("ham", "a dinner later"),
        ],
    )


def build_config(**overrides: Any) -> dict[str, Any]:
    """Return a tiny GPT configuration with ``overrides`` applied."""
    config: dict[str, Any] = {
        "vocab_size": VOCAB,
        "context_length": CONTEXT,
        "emb_dim": EMB_DIM,
        "n_heads": HEADS,
        "n_layers": LAYERS,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }
    config.update(overrides)
    return config


def build_model(**overrides: Any) -> GPTModel:
    """Return a tiny untrained GPT in evaluation mode."""
    model = GPTModel(build_config(**overrides))
    model.eval()
    return model


def batch(rows: int = 2, length: int = 5) -> torch.Tensor:
    """A deterministic batch of token ids inside the vocabulary."""
    generator = torch.Generator().manual_seed(7)
    return torch.randint(1, VOCAB, (rows, length), dtype=torch.int64, generator=generator)


# ---------------------------------------------------------------------------
# SpamDataset: shapes, labels, rectangularity
# ---------------------------------------------------------------------------
def test_length_is_the_number_of_csv_rows(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), pad_token_id=0)
    assert len(dataset) == 4


def test_items_are_an_int64_id_vector_and_an_int64_scalar(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), pad_token_id=0)
    ids, label = dataset[0]
    assert ids.dtype == torch.int64
    assert ids.shape == (dataset.max_length,)
    assert label.dtype == torch.int64
    assert label.shape == ()


def test_ham_and_spam_become_class_zero_and_one(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), pad_token_id=0)
    assert dataset.labels == [LABEL_TO_ID["spam"], LABEL_TO_ID["ham"]] * 2 == [1, 0, 1, 0]
    assert LABEL_TO_ID == {"ham": 0, "spam": 1}


def test_every_row_decodes_back_to_its_own_message_before_padding(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), pad_token_id=0)
    tokenizer = WordTokenizer()
    expected = ["win cash prize claim", "the win cash claim"]
    spam_rows = [index for index, label in enumerate(dataset.labels) if label == 1]
    for index, text in zip(spam_rows, expected, strict=True):
        expected_ids = tokenizer.encode(text)
        # The leading ids are the message; the rest of the row is padding.
        assert dataset[index][0].tolist()[: len(expected_ids)] == expected_ids
        assert len(expected_ids) < dataset.max_length


def test_the_default_width_is_the_longest_encoded_message(csv_file: Path) -> None:
    # "dinner tonight the meeting noon later" is six words, the widest row.
    dataset = SpamDataset(csv_file, WordTokenizer(), pad_token_id=0)
    assert dataset.max_length == 6


def test_shorter_rows_are_padded_with_the_requested_pad_id(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), pad_token_id=0)
    ids = dataset[0][0].tolist()
    assert ids == [2, 3, 4, 5, 0, 0]
    assert ids.count(0) == dataset.max_length - 4


def test_the_default_pad_id_is_gpt2_endoftext() -> None:
    assert DEFAULT_PAD_TOKEN_ID == 50256


def test_an_explicit_pad_id_is_used_instead_of_the_default(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), pad_token_id=7)
    assert dataset[0][0].tolist() == [2, 3, 4, 5, 7, 7]
    assert dataset.pad_token_id == 7


def test_a_shorter_max_length_truncates_from_the_end(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), max_length=3, pad_token_id=0)
    assert dataset.max_length == 3
    assert dataset[1][0].tolist() == [6, 7, 10]
    assert all(item[0].shape == (3,) for item in dataset)


def test_a_longer_max_length_pads_every_row(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), max_length=9, pad_token_id=0)
    assert all(item[0].shape == (9,) for item in dataset)
    assert dataset[1][0].tolist() == [6, 7, 10, 8, 9, 12, 0, 0, 0]


def test_truncation_then_padding_keeps_the_width_exact(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), max_length=2, pad_token_id=0)
    assert dataset[1][0].tolist() == [6, 7]


def test_the_dataset_is_deterministic(csv_file: Path) -> None:
    first = SpamDataset(csv_file, WordTokenizer(), pad_token_id=0)
    second = SpamDataset(csv_file, WordTokenizer(), pad_token_id=0)
    assert first.encoded_texts == second.encoded_texts
    assert first.labels == second.labels
    assert first.max_length == second.max_length


def test_unknown_words_fall_back_to_the_tokenizers_own_policy(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "unknown.csv", [("ham", "mystery words here")])
    dataset = SpamDataset(path, WordTokenizer(), pad_token_id=0)
    assert dataset[0][0].tolist() == [0, 0, 0]
    assert dataset.max_length == 3


def test_the_ids_are_accepted_by_a_matching_tiny_model(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), pad_token_id=0)
    model = build_model()
    with torch.no_grad():
        logits = model(torch.stack([dataset[index][0] for index in range(len(dataset))]))
    assert logits.shape == (4, dataset.max_length, VOCAB)


# ---------------------------------------------------------------------------
# SpamDataset: invalid inputs
# ---------------------------------------------------------------------------
def test_a_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="classification CSV not found"):
        SpamDataset(tmp_path / "absent.csv", WordTokenizer())


def test_missing_columns_are_named(tmp_path: Path) -> None:
    path = tmp_path / "wrong.csv"
    pd.DataFrame({"Label": ["ham"], "Text": ["dinner"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"missing required columns \['label', 'text'\]"):
        SpamDataset(path, WordTokenizer())


def test_an_unknown_label_is_rejected(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "labels.csv", [("ham", "dinner"), ("eggs", "spam")])
    with pytest.raises(ValueError, match=r"unknown labels \['eggs'\]"):
        SpamDataset(path, WordTokenizer())


def test_an_empty_csv_is_rejected(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "empty.csv", [])
    with pytest.raises(ValueError, match="contains no rows"):
        SpamDataset(path, WordTokenizer())


@pytest.mark.parametrize("bad_length", [0, -3, 2.5, True])
def test_a_bad_max_length_is_rejected(csv_file: Path, bad_length: Any) -> None:
    with pytest.raises(ValueError, match="max_length must be a positive integer or None"):
        SpamDataset(csv_file, WordTokenizer(), max_length=bad_length)


@pytest.mark.parametrize("bad_pad", [-1, 1.5, True])
def test_a_bad_pad_token_id_is_rejected(csv_file: Path, bad_pad: Any) -> None:
    with pytest.raises(ValueError, match="pad_token_id must be a non-negative integer"):
        SpamDataset(csv_file, WordTokenizer(), pad_token_id=bad_pad)


# ---------------------------------------------------------------------------
# replace_output_head: shapes and freezing
# ---------------------------------------------------------------------------
def test_the_head_is_replaced_by_the_classifier_width() -> None:
    model = replace_output_head(build_model())
    assert isinstance(model.out_head, torch.nn.Linear)
    assert model.out_head.in_features == EMB_DIM
    assert model.out_head.out_features == 2
    assert model.out_head.weight.shape == (2, EMB_DIM)
    assert model.out_head.bias is not None


def test_the_forward_pass_now_returns_one_logit_per_class() -> None:
    model = replace_output_head(build_model())
    with torch.no_grad():
        logits = model(batch(rows=3, length=4))
    assert logits.shape == (3, 4, 2)
    assert logits.dtype == torch.float32


def test_the_function_returns_the_same_mutated_model() -> None:
    model = build_model()
    assert replace_output_head(model) is model


def test_every_pretrained_parameter_is_frozen() -> None:
    model = replace_output_head(build_model())
    backbone = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("out_head.")
    ]
    assert backbone  # there is something to freeze
    assert all(not parameter.requires_grad for parameter in backbone)


def test_only_the_new_head_is_trainable() -> None:
    model = replace_output_head(build_model())
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["out_head.weight", "out_head.bias"]
    assert count_parameters(model, trainable_only=True) == 2 * EMB_DIM + 2


def test_the_head_width_matches_every_model_size() -> None:
    model = replace_output_head(build_model(emb_dim=16, n_heads=4), num_classes=5)
    assert model.out_head.weight.shape == (5, 16)
    with torch.no_grad():
        assert model(batch(rows=1, length=3)).shape == (1, 3, 5)


def test_a_seeded_call_produces_identical_heads() -> None:
    torch.manual_seed(11)
    first = replace_output_head(build_model())
    torch.manual_seed(11)
    second = replace_output_head(build_model())
    assert torch.equal(first.out_head.weight, second.out_head.weight)
    assert torch.equal(first.out_head.bias, second.out_head.bias)


def test_the_state_dict_now_holds_the_classifier_names() -> None:
    model = replace_output_head(build_model())
    state = model.state_dict()
    assert state["out_head.weight"].shape == (2, EMB_DIM)
    assert state["out_head.bias"].shape == (2,)
    assert "tok_emb.weight" in state


# ---------------------------------------------------------------------------
# replace_output_head: gradients and optimization behaviour
# ---------------------------------------------------------------------------
def test_backward_reaches_the_head_and_skips_the_frozen_backbone() -> None:
    model = replace_output_head(build_model())
    model.train()
    ids = batch(rows=2, length=5)
    target = torch.tensor([0, 1])
    loss = F.cross_entropy(model(ids)[:, -1, :], target)
    loss.backward()
    assert model.out_head.weight.grad is not None
    assert torch.isfinite(model.out_head.weight.grad).all()
    assert model.tok_emb.weight.grad is None
    assert model.trf_blocks[0].att.W_query.weight.grad is None


def test_one_optimizer_step_changes_the_head_and_not_the_backbone() -> None:
    model = replace_output_head(build_model())
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.1
    )
    before = model.tok_emb.weight.detach().clone()
    head_before = model.out_head.weight.detach().clone()
    model.train()
    optimizer.zero_grad()
    loss = F.cross_entropy(model(batch(rows=2, length=4))[:, -1, :], torch.tensor([0, 1]))
    loss.backward()
    optimizer.step()
    assert not torch.equal(head_before, model.out_head.weight)
    assert torch.equal(before, model.tok_emb.weight)


def test_a_frozen_parameter_receives_no_gradient_from_any_loss() -> None:
    model = replace_output_head(build_model())
    model(batch()).pow(2).sum().backward()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)


def test_an_optimizer_built_before_the_swap_never_updates_the_new_head() -> None:
    model = build_model()
    stale_optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    replace_output_head(model)
    head_before = model.out_head.weight.detach().clone()
    model.train()
    stale_optimizer.zero_grad()
    loss = F.cross_entropy(model(batch(rows=2, length=4))[:, -1, :], torch.tensor([1, 0]))
    loss.backward()
    stale_optimizer.step()
    assert torch.equal(head_before, model.out_head.weight)


# ---------------------------------------------------------------------------
# replace_output_head: invalid inputs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_classes", [1, 0, -2])
def test_a_class_count_below_two_is_rejected(bad_classes: int) -> None:
    with pytest.raises(ValueError, match=f"num_classes must be at least 2, got {bad_classes}"):
        replace_output_head(build_model(), num_classes=bad_classes)


@pytest.mark.parametrize("bad_classes", [True, 2.0, "2"])
def test_a_non_integer_class_count_is_rejected(bad_classes: Any) -> None:
    with pytest.raises(ValueError, match="num_classes must be an integer"):
        replace_output_head(build_model(), num_classes=bad_classes)


def test_a_model_without_an_out_head_is_rejected() -> None:
    with pytest.raises(ValueError, match="must expose a torch.nn.Linear attribute named 'out_head'"):
        replace_output_head(torch.nn.Linear(4, 3))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The two pieces together: a full tiny training step on real items
# ---------------------------------------------------------------------------
def test_a_batch_of_dataset_items_trains_the_head(csv_file: Path) -> None:
    dataset = SpamDataset(csv_file, WordTokenizer(), pad_token_id=0)
    torch.manual_seed(0)
    model = replace_output_head(build_model())
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.5
    )
    ids = torch.stack([dataset[index][0] for index in range(len(dataset))])
    targets = torch.stack([dataset[index][1] for index in range(len(dataset))])
    model.train()
    losses = []
    for _ in range(12):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(ids)[:, -1, :], targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    model.eval()
    with torch.no_grad():
        predictions = model(ids)[:, -1, :].argmax(dim=-1)
    assert torch.equal(predictions, targets)
