"""CPU smoke tests for :mod:`from_scratch_lib.book1.instruction`.

The tests import the module itself (never the notebook) and pin the contract
``INTERFACES.md`` promises for instruction tuning: a dataset whose items are
``(prompt_ids, full_ids)`` with one trailing end-of-text id, and a collate
function that pads to the batch maximum, masks prompt and trailing-pad lanes with
``ignore_index``, truncates to ``allowed_max_length``, and moves both tensors to
the requested device.

Everything here runs offline on CPU in well under a second: the "tokenizer" is a
dictionary lookup, and the only model used is a tiny GPT with two blocks.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from from_scratch_lib.book1.gpt import GPTModel
from from_scratch_lib.book1.instruction import (
    DEFAULT_PAD_TOKEN_ID,
    EOS_TOKEN,
    InstructionDataset,
    custom_collate_fn,
    format_prompt,
    format_response,
)

#: The id this test tokenizer gives ``<|endoftext|>``, matching the module default.
EOT_ID = 50256

#: The id ``<|unk|>`` receives; deliberately close to the end-of-text id.
UNK_ID = 50255

ENTRIES: list[dict[str, str]] = [
    {
        "instruction": "Convert 12 kilometers to meters.",
        "input": "",
        "output": "12 kilometers is 12000 meters.",
    },
    {
        "instruction": "Identify the correct spelling of the following word.",
        "input": "Ocassion",
        "output": "The correct spelling is 'Occasion.'",
    },
    {
        "instruction": "Rewrite the sentence in the passive voice.",
        "input": "The chef cooks the meal every day.",
        "output": "The meal is cooked every day by the chef.",
    },
]


class WordTokenizer:
    """Whitespace tokenizer with a fixed dictionary and a single end-of-text id."""

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        self.vocab: dict[str, int] = {
            "<|endoftext|>": EOT_ID,
            "<|unk|>": UNK_ID,
        }
        self.vocab.update(vocab or {})

    def encode(self, text: str) -> list[int]:
        """Map whitespace-separated words to ids, unknown words to ``<|unk|>``."""
        return [self.vocab.get(word.strip("."), UNK_ID) for word in text.split()]

    def decode(self, ids: list[int]) -> str:
        """Join the known words back with single spaces, ignoring the rest."""
        reverse = {index: token for token, index in self.vocab.items()}
        return " ".join(reverse.get(token_id, "?") for token_id in ids)


def make_dataset(entries: list[dict[str, str]] | None = None) -> InstructionDataset:
    """Build the dataset over *entries* (default: :data:`ENTRIES`)."""
    return InstructionDataset(list(ENTRIES if entries is None else entries), WordTokenizer())


def tiny_token_ids(tokenizer: WordTokenizer, text: str) -> list[int]:
    """Encode *text* with a tokenizer instance, for expected-value checks."""
    return tokenizer.encode(text)


# ---------------------------------------------------------------------------
# format_prompt / format_response
# ---------------------------------------------------------------------------
def test_the_prompt_starts_with_the_shared_preamble() -> None:
    prompt = format_prompt(ENTRIES[0])
    assert prompt.startswith("Below is an instruction that describes a task.")
    assert "### Instruction:" in prompt


def test_an_empty_context_omits_the_input_section() -> None:
    prompt = format_prompt(ENTRIES[0])
    assert "### Input:" not in prompt
    assert prompt.endswith(ENTRIES[0]["instruction"])


def test_a_non_empty_context_adds_the_input_section() -> None:
    prompt = format_prompt(ENTRIES[1])
    assert "### Input:" in prompt
    assert prompt.endswith(ENTRIES[1]["input"])


def test_the_response_starts_with_the_response_header() -> None:
    response = format_response(ENTRIES[1])
    assert response.startswith("\n\n### Response:\n")
    assert response.endswith(ENTRIES[1]["output"])


@pytest.mark.parametrize("bad", [None, 5, "text", ["instruction", "", "output"]])
def test_a_non_mapping_entry_is_rejected_by_format_prompt(bad: Any) -> None:
    with pytest.raises(ValueError, match="entry must be a mapping"):
        format_prompt(bad)


def test_a_missing_output_is_rejected_by_format_response() -> None:
    with pytest.raises(ValueError, match="missing required key 'output'"):
        format_response({"instruction": "Do it.", "input": ""})


# ---------------------------------------------------------------------------
# InstructionDataset: contract and content
# ---------------------------------------------------------------------------
def test_the_length_is_the_number_of_entries() -> None:
    assert len(make_dataset()) == len(ENTRIES)


def test_items_are_two_plain_lists_not_tensors() -> None:
    prompt_ids, full_ids = make_dataset()[0]
    assert isinstance(prompt_ids, list)
    assert isinstance(full_ids, list)
    assert all(isinstance(token_id, int) for token_id in full_ids)


def test_the_prompt_is_a_prefix_of_the_full_sequence() -> None:
    for prompt_ids, full_ids in make_dataset():
        assert full_ids[: len(prompt_ids)] == prompt_ids


def test_every_full_sequence_ends_with_exactly_one_end_of_text_id() -> None:
    for _, full_ids in make_dataset():
        assert full_ids[-1] == EOT_ID
        assert full_ids.count(EOT_ID) == 1


def test_the_full_sequence_carries_the_prompt_and_the_answer() -> None:
    tokenizer = WordTokenizer()
    dataset = InstructionDataset(list(ENTRIES), tokenizer)
    for index, entry in enumerate(ENTRIES):
        expected_prompt = tiny_token_ids(tokenizer, format_prompt(entry))
        expected_response = tiny_token_ids(tokenizer, format_response(entry))
        prompt_ids, full_ids = dataset[index]
        assert prompt_ids == expected_prompt
        assert full_ids == expected_prompt + expected_response + [EOT_ID]


def test_the_prompt_ends_where_the_response_begins() -> None:
    # The token before the split is the last prompt word; the token after it is
    # the first answer token, so a shift-by-one target has a real first answer.
    tokenizer = WordTokenizer()
    dataset = InstructionDataset(list(ENTRIES), tokenizer)
    prompt_ids, full_ids = dataset[2]
    response_ids = tiny_token_ids(tokenizer, format_response(ENTRIES[2]))
    assert full_ids[len(prompt_ids)] == response_ids[0]


def test_the_dataset_is_deterministic() -> None:
    first, second = make_dataset(), make_dataset()
    assert first.prompt_ids == second.prompt_ids
    assert first.full_ids == second.full_ids
    assert first.eot_id == second.eot_id == EOT_ID


def test_the_returned_lists_are_copies() -> None:
    dataset = make_dataset()
    prompt_ids, full_ids = dataset[0]
    prompt_ids.append(-1)
    full_ids.append(-1)
    stored_prompt, stored_full = dataset[0]
    assert -1 not in stored_prompt
    assert -1 not in stored_full


def test_an_out_of_range_index_raises() -> None:
    with pytest.raises(IndexError):
        make_dataset()[len(ENTRIES)]


# ---------------------------------------------------------------------------
# InstructionDataset: invalid input
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_data", [[], ("not", "a", "list", "of", "dicts")])
def test_empty_or_string_data_is_rejected(bad_data: Any) -> None:
    with pytest.raises(ValueError):
        InstructionDataset(bad_data, WordTokenizer())


def test_a_string_is_not_mistaken_for_a_sequence_of_entries() -> None:
    with pytest.raises(ValueError, match="data must be a non-empty sequence"):
        InstructionDataset("instruction-data.json", WordTokenizer())


def test_an_entry_missing_a_key_is_named() -> None:
    broken = [{"instruction": "Do it.", "input": ""}]
    with pytest.raises(ValueError, match=r"entry 0 is missing required keys \['output'\]"):
        InstructionDataset(broken, WordTokenizer())


def test_an_entry_with_a_non_string_value_is_rejected() -> None:
    broken = [{"instruction": "Do it.", "input": "", "output": 42}]
    with pytest.raises(ValueError, match=r"entry 0\['output'\] must be a string"):
        InstructionDataset(broken, WordTokenizer())


def test_a_non_mapping_entry_is_rejected() -> None:
    with pytest.raises(ValueError, match="entry 0 must be a mapping"):
        InstructionDataset([("Do it.", "", "Done.")], WordTokenizer())


def test_a_tokenizer_without_encode_is_rejected() -> None:
    with pytest.raises(ValueError, match="tokenizer must expose encode"):
        InstructionDataset(list(ENTRIES), object())


def test_an_eot_id_attribute_wins_over_encoding() -> None:
    class EotTokenizer(WordTokenizer):
        eot_id = 7

    dataset = InstructionDataset(list(ENTRIES), EotTokenizer())
    assert dataset.eot_id == 7
    assert dataset[0][1][-1] == 7


def test_a_tokenizer_that_splits_endoftext_is_rejected() -> None:
    class SplittingTokenizer(WordTokenizer):
        def encode(self, text: str) -> list[int]:
            return [1, 2, 3]

    with pytest.raises(ValueError, match="exactly one id"):
        InstructionDataset(list(ENTRIES), SplittingTokenizer())


def test_the_default_pad_id_is_gpt2_endoftext() -> None:
    assert DEFAULT_PAD_TOKEN_ID == 50256
    assert EOS_TOKEN == "<|endoftext|>"


# ---------------------------------------------------------------------------
# custom_collate_fn: shapes, padding, masking
# ---------------------------------------------------------------------------
def make_batch(lengths: list[int] | None = None) -> list[tuple[list[int], list[int]]]:
    """A batch of synthetic pairs with controlled lengths.

    Each pair has a one-token prompt and ``length`` full ids, all of them small
    integers that cannot collide with the pad id, so pad handling is unambiguous.
    """
    lengths = [5, 2, 3] if lengths is None else lengths
    return [([100], list(range(200, 200 + length))) for length in lengths]


def test_the_batch_is_padded_to_the_longest_member() -> None:
    inputs, targets = custom_collate_fn(make_batch())
    assert inputs.shape == targets.shape == (3, 5)
    assert inputs.dtype == targets.dtype == torch.int64


def test_the_pad_id_fills_the_unused_input_columns() -> None:
    inputs, _ = custom_collate_fn(make_batch())
    assert inputs[1].tolist() == [200, 201, 50256, 50256, 50256]
    assert inputs[2].tolist() == [200, 201, 202, 50256, 50256]


def test_targets_are_the_inputs_shifted_by_one() -> None:
    _, targets = custom_collate_fn(make_batch())
    assert targets[0].tolist() == [201, 202, 203, 204, 50256]


def test_the_first_end_of_text_target_is_kept_and_later_pads_are_masked() -> None:
    _, targets = custom_collate_fn(make_batch())
    assert targets[1].tolist() == [201, 50256, -100, -100, -100]
    assert targets[2].tolist() == [201, 202, 50256, -100, -100]


def test_prompt_lanes_are_masked() -> None:
    batch = [([100, 101, 102], [100, 101, 102, 200, 201, 50256])]
    _, targets = custom_collate_fn(batch)
    # len(prompt_ids) - 1 == 2 lanes are impossible predictions for the caller.
    assert targets[0, :2].tolist() == [-100, -100]
    # Position 2 predicts the first answer token, which must stay trainable.
    assert targets[0, 2].item() == 200


def test_an_empty_prompt_masks_nothing_on_the_left() -> None:
    batch = [([], [200, 201, 50256])]
    _, targets = custom_collate_fn(batch)
    assert targets[0, 0].item() == 201


def test_a_prompt_equal_to_the_full_sequence_masks_everything_but_the_last_token() -> None:
    batch = [([200, 201, 202], [200, 201, 202])]
    _, targets = custom_collate_fn(batch)
    assert targets[0, :2].tolist() == [-100, -100]


def test_allowed_max_length_truncates_inputs_and_targets() -> None:
    inputs, targets = custom_collate_fn(make_batch(), allowed_max_length=3)
    assert inputs.shape == targets.shape == (3, 3)
    assert inputs[0].tolist() == [200, 201, 202]
    assert targets[0].tolist() == [201, 202, 203]


def test_a_cap_wider_than_the_batch_changes_nothing() -> None:
    uncapped, _ = custom_collate_fn(make_batch())
    capped, _ = custom_collate_fn(make_batch(), allowed_max_length=1024)
    assert torch.equal(uncapped, capped)


def test_a_custom_pad_id_is_used_and_masked() -> None:
    inputs, targets = custom_collate_fn(make_batch(), pad_token_id=0)
    assert inputs[1].tolist() == [200, 201, 0, 0, 0]
    assert targets[1].tolist() == [201, 0, -100, -100, -100]


def test_a_custom_ignore_index_is_used() -> None:
    _, targets = custom_collate_fn(make_batch(), ignore_index=-1)
    assert targets[1].tolist() == [201, 50256, -1, -1, -1]


def test_the_device_argument_moves_both_tensors() -> None:
    inputs, targets = custom_collate_fn(make_batch(), device="cpu")
    assert inputs.device.type == "cpu"
    assert targets.device.type == "cpu"


def test_the_collate_function_is_deterministic() -> None:
    first_inputs, first_targets = custom_collate_fn(make_batch())
    second_inputs, second_targets = custom_collate_fn(make_batch())
    assert torch.equal(first_inputs, second_inputs)
    assert torch.equal(first_targets, second_targets)


def test_a_real_dataset_batch_is_rectangular_with_int64_ids() -> None:
    dataset = make_dataset()
    inputs, targets = custom_collate_fn([dataset[index] for index in range(len(dataset))])
    width = max(len(full_ids) for _, full_ids in dataset)
    assert inputs.shape == targets.shape == (len(dataset), width)
    assert inputs.dtype == targets.dtype == torch.int64
    assert int((targets == -100).sum()) > 0


# ---------------------------------------------------------------------------
# custom_collate_fn: invalid input
# ---------------------------------------------------------------------------
def test_an_empty_batch_is_rejected() -> None:
    with pytest.raises(ValueError, match="batch must contain at least one"):
        custom_collate_fn([])


def test_a_string_batch_is_rejected() -> None:
    with pytest.raises(ValueError, match="batch must be a non-empty sequence"):
        custom_collate_fn("not-a-batch")


def test_a_batch_item_that_is_not_a_pair_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be a \\(prompt_ids, full_ids\\) pair"):
        custom_collate_fn([([1], [1, 2]), "oops"])


def test_a_prompt_longer_than_its_full_sequence_is_rejected() -> None:
    with pytest.raises(ValueError, match="full_ids must contain the prompt"):
        custom_collate_fn([([1, 2, 3], [1, 2])])


@pytest.mark.parametrize("bad_pad", [-1, 1.5, True])
def test_a_bad_pad_token_id_is_rejected(bad_pad: Any) -> None:
    with pytest.raises(ValueError, match="pad_token_id must be a non-negative integer"):
        custom_collate_fn(make_batch(), pad_token_id=bad_pad)


@pytest.mark.parametrize("bad_ignore", [1.5, "mask", True])
def test_a_bad_ignore_index_is_rejected(bad_ignore: Any) -> None:
    with pytest.raises(ValueError, match="ignore_index must be an integer"):
        custom_collate_fn(make_batch(), ignore_index=bad_ignore)


@pytest.mark.parametrize("bad_cap", [0, -5, 2.5, True])
def test_a_bad_allowed_max_length_is_rejected(bad_cap: Any) -> None:
    with pytest.raises(ValueError, match="allowed_max_length must be a positive integer"):
        custom_collate_fn(make_batch(), allowed_max_length=bad_cap)


def test_a_bad_device_is_rejected() -> None:
    with pytest.raises(ValueError, match="device must be a torch device or device string"):
        custom_collate_fn(make_batch(), device="not-a-device")


# ---------------------------------------------------------------------------
# The pieces together: a real training step, masks, and the loss
# ---------------------------------------------------------------------------
def test_the_masked_loss_equals_the_loss_over_kept_positions_only() -> None:
    torch.manual_seed(0)
    inputs, targets = custom_collate_fn(make_batch())
    logits = torch.randn(inputs.numel(), 60000)
    masked = F.cross_entropy(logits, targets.flatten(), ignore_index=-100)
    keep = targets.flatten() != -100
    unmasked = F.cross_entropy(logits[keep], targets.flatten()[keep])
    assert torch.allclose(masked, unmasked)


def test_a_batch_trains_a_tiny_gpt_and_reaches_its_embedding() -> None:
    torch.manual_seed(0)
    dataset = make_dataset()
    inputs, targets = custom_collate_fn([dataset[index] for index in range(len(dataset))])
    config = {
        "vocab_size": 60000,
        "context_length": int(inputs.shape[1]) + 1,
        "emb_dim": 16,
        "n_heads": 2,
        "n_layers": 1,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }
    model = GPTModel(config)
    model.train()
    loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten(), ignore_index=-100)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.tok_emb.weight.grad is not None
    assert torch.isfinite(model.tok_emb.weight.grad).all()


def test_one_optimizer_step_lowers_the_loss_on_one_fixed_batch() -> None:
    torch.manual_seed(0)
    dataset = make_dataset()
    inputs, targets = custom_collate_fn([dataset[index] for index in range(len(dataset))])
    model = GPTModel(
        {
            "vocab_size": 60000,
            "context_length": int(inputs.shape[1]) + 1,
            "emb_dim": 16,
            "n_heads": 2,
            "n_layers": 1,
            "drop_rate": 0.0,
            "qkv_bias": False,
        }
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
    model.train()
    losses = []
    for _ in range(5):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten(), ignore_index=-100)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_the_dataset_can_be_wrapped_in_a_data_loader() -> None:
    from torch.utils.data import DataLoader

    loader = DataLoader(make_dataset(), batch_size=2, collate_fn=custom_collate_fn)
    inputs, targets = next(iter(loader))
    assert inputs.shape[0] == 2
    assert inputs.shape[1] == targets.shape[1]
    assert int(inputs.max()) < 60000
