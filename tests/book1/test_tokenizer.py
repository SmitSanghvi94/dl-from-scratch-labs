"""CPU smoke tests for :mod:`from_scratch_lib.book1.tokenizer`.

The tests import the module directly (never the notebook) and pin down the pieces
downstream lessons depend on: deterministic vocabulary ids, the ``<|unk|>``
fallback, the space-joining ``decode``, input validation, and the strict contract
of the GPT-2 entry point.  Everything here runs offline on CPU in well under a
second: the GPT-2 tests never ask ``tiktoken`` for the published table, they check
the cache pinning and the ``INTERFACES.md`` signature instead.
"""

from __future__ import annotations

import inspect
import os

import pytest

from from_scratch_lib.book1 import tokenizer as tokenizer_module
from from_scratch_lib.book1.tokenizer import (
    EOS_TOKEN,
    SPECIAL_TOKENS,
    UNK_TOKEN,
    SimpleTokenizerV2,
    build_vocab,
    get_gpt2_encoding,
    tokenize,
)
from from_scratch_lib.common import find_repo_root

TEXT = "The lamp was cold. The sea did not care!"


def test_special_tokens_are_reserved_in_order() -> None:
    assert SPECIAL_TOKENS == ("<|endoftext|>", "<|unk|>")
    assert EOS_TOKEN == "<|endoftext|>"
    assert UNK_TOKEN == "<|unk|>"


def test_tokenize_splits_words_punctuation_and_double_dash() -> None:
    assert tokenize("Wait-- what?") == ["Wait", "--", "what", "?"]
    assert tokenize("The lamp was cold.") == ["The", "lamp", "was", "cold", "."]
    assert tokenize("a  b") == ["a", "b"]  # no empty token for two spaces
    assert tokenize("") == []
    assert all(isinstance(token, str) for token in tokenize(TEXT))


def test_build_vocab_puts_specials_first_then_sorted_tokens() -> None:
    vocab = build_vocab("b a b a c")
    assert list(vocab)[:2] == list(SPECIAL_TOKENS)
    assert list(vocab)[2:] == ["a", "b", "c"]
    assert vocab["<|endoftext|>"] == 0
    assert vocab["<|unk|>"] == 1
    assert vocab["a"] == 2
    assert vocab["c"] == 4


def test_build_vocab_accepts_custom_specials_and_empty_text() -> None:
    custom = build_vocab("b a", special_tokens=("<pad>",))
    assert list(custom) == ["<pad>", "a", "b"]
    assert build_vocab("") == {"<|endoftext|>": 0, "<|unk|>": 1}


def test_build_vocab_rejects_duplicate_specials() -> None:
    with pytest.raises(ValueError, match="special_tokens must be unique"):
        build_vocab("a", special_tokens=("<|unk|>", "<|unk|>"))


def test_build_vocab_does_not_repeat_a_special_found_in_text() -> None:
    vocab = build_vocab("a <|unk|> b")
    assert list(vocab) == ["<|endoftext|>", "<|unk|>", "a", "b"]
    assert len(vocab) == 4


def test_build_vocab_is_deterministic() -> None:
    assert build_vocab(TEXT) == build_vocab(TEXT)
    assert build_vocab(TEXT, ("<|endoftext|>",)) == build_vocab(
        TEXT, ("<|endoftext|>",)
    )


def test_encode_maps_unknown_words_to_unk() -> None:
    vocab = build_vocab("tea pot")
    tokenizer = SimpleTokenizerV2(vocab)
    assert tokenizer.encode("tea pot") == [vocab["tea"], vocab["pot"]]
    assert tokenizer.encode("kettle") == [vocab[UNK_TOKEN]]
    assert tokenizer.encode("") == []
    assert tokenizer.vocab_size == len(vocab)


def test_decode_joins_tokens_with_one_space() -> None:
    vocab = build_vocab("tea?")
    tokenizer = SimpleTokenizerV2(vocab)
    assert tokenizer.decode(tokenizer.encode("tea?")) == "tea ?"
    assert tokenizer.decode([]) == ""


def test_round_trip_preserves_the_token_sequence() -> None:
    tokenizer = SimpleTokenizerV2(build_vocab(TEXT))
    ids = tokenizer.encode(TEXT)
    assert all(isinstance(token_id, int) for token_id in ids)
    assert tokenize(tokenizer.decode(ids)) == tokenize(TEXT)


def test_decode_unknown_id_raises_key_error() -> None:
    tokenizer = SimpleTokenizerV2(build_vocab("tea"))
    with pytest.raises(KeyError):
        tokenizer.decode([10_000])


def test_constructor_validation() -> None:
    with pytest.raises(ValueError, match="vocab must not be empty"):
        SimpleTokenizerV2({})
    with pytest.raises(ValueError, match="unknown token"):
        SimpleTokenizerV2({"tea": 0, "pot": 1})
    with pytest.raises(ValueError, match="duplicate token ids"):
        SimpleTokenizerV2({"<|unk|>": 0, "tea": 0})


def test_gpt2_entry_point_matches_the_interface() -> None:
    signature = inspect.signature(get_gpt2_encoding)
    assert not signature.parameters
    assert str(signature.return_annotation) == "tiktoken.Encoding"


def test_gpt2_cache_dir_lives_under_artifacts() -> None:
    cache = tokenizer_module._tiktoken_cache_dir()
    artifacts = find_repo_root() / "artifacts"
    assert cache.is_dir()
    assert artifacts in cache.parents
    assert cache.name == "tiktoken_cache"


def test_get_gpt2_encoding_pins_the_cache_and_requests_the_gpt2_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import tiktoken

    sentinel = object()
    requested: list[str] = []

    def fake_get_encoding(name: str) -> object:
        requested.append(name)
        return sentinel

    monkeypatch.setattr(tiktoken, "get_encoding", fake_get_encoding)
    monkeypatch.setattr(tokenizer_module, "_tiktoken_cache_dir", lambda: tmp_path)
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    try:
        assert get_gpt2_encoding() is sentinel
        assert requested == ["gpt2"]
        assert os.environ["TIKTOKEN_CACHE_DIR"] == str(tmp_path)
    finally:
        os.environ.pop("TIKTOKEN_CACHE_DIR", None)
