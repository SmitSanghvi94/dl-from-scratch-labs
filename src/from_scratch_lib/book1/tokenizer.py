"""Word-level tokenizer and GPT-2 byte-pair-encoding access.

The M7 pipeline needs two very different tokenizers, and this module keeps both in
one place:

* :class:`SimpleTokenizerV2` is the small, fully auditable word-level tokenizer
  built by hand in the M7.1 lesson.  It is useful for teaching because every step
  (splitting, vocabulary lookup, unknown-word fallback) is visible Python.
* :func:`get_gpt2_encoding` returns the production byte-pair-encoding (BPE)
  tokenizer used by GPT-2, GPT-3, and the original ChatGPT model.  It never
  raises on an unseen word: BPE falls back to subword pieces and, in the worst
  case, to individual bytes.  That function needs GPT-2's published merge table,
  which ``tiktoken`` downloads once into a local cache; every other callable in
  this module works offline with no data at all.

Contract (see ``INTERFACES.md``): ``build_vocab`` lists the special tokens first
and then every other unique token in alphabetical order; ``encode`` maps any token
missing from the vocabulary to ``<|unk|>``; ``decode`` joins tokens with exactly
one space, so it is the inverse of ``encode`` at the token level, not at the
character level.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - imported only for type checkers
    import tiktoken

__all__ = [
    "SPECIAL_TOKENS",
    "EOS_TOKEN",
    "UNK_TOKEN",
    "SimpleTokenizerV2",
    "build_vocab",
    "get_gpt2_encoding",
    "tokenize",
]

#: Reserved control tokens.  ``<|endoftext|>`` separates unrelated documents and
#: ``<|unk|>`` stands in for any word the vocabulary has never seen.
SPECIAL_TOKENS: tuple[str, ...] = ("<|endoftext|>", "<|unk|>")

EOS_TOKEN: str = SPECIAL_TOKENS[0]
UNK_TOKEN: str = SPECIAL_TOKENS[1]

#: One character class for punctuation, one alternative for the em-dash written as
#: two hyphens, and ``\s`` for whitespace.  The surrounding parentheses make
#: ``re.split`` keep the separators, so nothing is silently dropped.
_SPLIT_PATTERN = re.compile(r"""([,.:;?_!"()']|--|\s)""")


def tokenize(text: str) -> list[str]:
    """Split *text* into word and punctuation tokens.

    Whitespace separators are removed, so ``"tea?"`` becomes ``["tea", "?"]`` and
    the string ``"a  b"`` (two spaces) yields ``["a", "b"]`` rather than an empty
    token.  Capitalisation is preserved: ``"The"`` and ``"the"`` are different
    tokens, which lets a model learn where sentences begin.

    Args:
        text: Any string, including empty strings.

    Returns:
        The tokens of *text* in their original order.

    Examples:
        >>> tokenize("Wait-- what?")
        ['Wait', '--', 'what', '?']
    """
    pieces = _SPLIT_PATTERN.split(text)
    return [piece.strip() for piece in pieces if piece.strip()]


def build_vocab(
    text: str, special_tokens: Sequence[str] = SPECIAL_TOKENS
) -> dict[str, int]:
    """Build a token-to-integer mapping from *text*.

    The reserved *special_tokens* always come first and keep their given order;
    every other unique token follows in alphabetical order.  Deterministic ids
    matter because they are hard-coded into checkpoints: rebuilding the same
    vocabulary from the same corpus must produce the same integers.

    Args:
        text: The training corpus used to discover tokens.
        special_tokens: Reserved tokens placed before the corpus tokens.

    Returns:
        A new ``dict`` mapping each token to a unique 0-based integer id.

    Raises:
        ValueError: If *special_tokens* contains duplicates.  Duplicated ids would
            make ``decode`` ambiguous.
    """
    ordered: list[str] = list(dict.fromkeys(special_tokens))
    if len(ordered) != len(special_tokens):
        raise ValueError(
            "special_tokens must be unique; got "
            f"{list(special_tokens)!r} with a repeated entry"
        )

    known = set(ordered)
    for token in sorted(set(tokenize(text))):
        if token not in known:
            ordered.append(token)
            known.add(token)
    return {token: index for index, token in enumerate(ordered)}


class SimpleTokenizerV2:
    """A word-level tokenizer that maps unknown words to ``<|unk|>``.

    Both directions of the mapping are stored at construction time, so ``encode``
    and ``decode`` are O(1) dictionary lookups per token.  ``decode`` joins the
    tokens with one space; punctuation therefore comes back with a space in front
    of it (``"tea ?"``), which is a property of this tokenizer, not a bug.

    Args:
        vocab: Mapping from token strings to integer ids.  Must contain
            ``"<|unk|>"`` so unknown words have somewhere to go.

    Raises:
        ValueError: If *vocab* is empty, has no ``"<|unk|>"`` token, or assigns
            the same id to two different tokens.
    """

    def __init__(self, vocab: Mapping[str, int]) -> None:
        if not vocab:
            raise ValueError("vocab must not be empty")
        self._str_to_int: dict[str, int] = dict(vocab)
        self._int_to_str: dict[int, str] = {
            index: token for token, index in self._str_to_int.items()
        }
        if len(self._int_to_str) != len(self._str_to_int):
            counts: dict[int, int] = {}
            for index in self._str_to_int.values():
                counts[index] = counts.get(index, 0) + 1
            repeated = sorted(index for index, count in counts.items() if count > 1)
            raise ValueError(f"duplicate token ids in vocab: {repeated}")
        if UNK_TOKEN not in self._str_to_int:
            raise ValueError(
                f"vocab must contain the unknown token {UNK_TOKEN!r} "
                f"(got {len(self._str_to_int)} tokens)"
            )

    def encode(self, text: str) -> list[int]:
        """Convert *text* into token ids, mapping unseen words to ``<|unk|>``."""
        unknown_id = self._str_to_int[UNK_TOKEN]
        return [self._str_to_int.get(token, unknown_id) for token in tokenize(text)]

    def decode(self, ids: Sequence[int]) -> str:
        """Convert token ids back into text, joining tokens with one space.

        Raises:
            KeyError: If an id is not present in the vocabulary.
        """
        return " ".join(self._int_to_str[token_id] for token_id in ids)

    @property
    def vocab_size(self) -> int:
        """Number of distinct tokens the tokenizer can represent."""
        return len(self._str_to_int)


def _tiktoken_cache_dir() -> Path:
    """Return the ``artifacts`` subdirectory used as ``tiktoken``'s table cache."""
    from from_scratch_lib.common import get_artifacts_dir

    return get_artifacts_dir("fixtures/book1_tokenization/tiktoken_cache")


def get_gpt2_encoding() -> tiktoken.Encoding:
    """Return the byte-pair-encoding tokenizer used by GPT-2.

    ``tiktoken`` ships the BPE *engine*; GPT-2's merge *table* is data.  On first
    use ``tiktoken`` fetches two content-hashed files — ``1,042,301`` and
    ``456,318`` bytes, about 1.4 MiB together — from
    ``openaipublic.blob.core.windows.net``, stores them in a cache directory, and
    reads that cache on every later call.  So the first call on a machine needs
    network access and later calls do not.

    This function points ``TIKTOKEN_CACHE_DIR`` at
    ``artifacts/fixtures/book1_tokenization/tiktoken_cache`` when the variable is
    not already set, so the cache lives somewhere predictable and gitignored
    instead of in a temporary directory.

    The encoding has a fixed vocabulary of 50,257 tokens and maps unseen words to
    subword pieces instead of an ``<|unk|>`` token.  Code that must run offline
    (the M7.1 notebook and its tests) should build a small local merge table with
    :class:`tiktoken.Encoding` rather than call this function.
    """
    import os

    import tiktoken

    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(_tiktoken_cache_dir()))
    return tiktoken.get_encoding("gpt2")
