"""CPU smoke test for ``from_scratch_lib.book2.chat`` (M10.3).

Both pieces under test are model- and tokenizer-agnostic, so the fixtures here
stay tiny and readable.  The tokenizer is character level and returns the same
``.ids`` wrapper a ``tokenizers.Tokenizer`` returns; the model predicts
``(last id + 1) % vocab_size`` at every position, which makes every generated id
predictable by hand.  That is what lets the expected strings below be written as
literals instead of recomputed from the implementation.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
from torch import nn

from from_scratch_lib.book2.chat import MAX_TURNS, ChatSession, format_chat_prompt

# Stub vocabulary: 0 = unknown, 1 = <|im_end|>, 2 = <|endoftext|>, then characters.
UNK_ID = 0
END_ID = 1
EOT_ID = 2
STUB_CHARS = "ab\ncd"
VOCAB_SIZE = 3 + len(STUB_CHARS)


class _Encoding:
    """The ``.ids`` object a ``tokenizers.Tokenizer.encode`` call returns."""

    def __init__(self, ids: list[int]) -> None:
        self.ids = list(ids)


class StubTokenizer:
    """Character-level tokenizer with the surface ``ChatSession`` uses.

    Every character of ``chars`` gets its own id; anything else becomes the
    unknown id, and the two chat markers are registered as single ids.
    """

    def __init__(self, *, plain_encode: bool = False) -> None:
        self.char_to_id = {char: 3 + index for index, char in enumerate(STUB_CHARS)}
        self.id_to_char = {token: char for char, token in self.char_to_id.items()}
        self.plain_encode = plain_encode

    def token_to_id(self, token: str) -> int | None:
        return {"<|im_end|>": END_ID, "<|endoftext|>": EOT_ID}.get(token)

    def encode(self, text: str) -> _Encoding | list[int]:
        ids = [self.char_to_id.get(char, UNK_ID) for char in text]
        return ids if self.plain_encode else _Encoding(ids)

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_char.get(token, "") for token in ids)


class PlusOneModel(nn.Module):
    """A stateless model whose argmax is ``(last id + 1) % vocab_size``."""

    def __init__(self, context_length: int | None = 64) -> None:
        super().__init__()
        self.width = context_length
        if context_length is not None:
            self.context_length = context_length
        self.input_widths: list[int] = []

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        self.input_widths.append(int(idx.shape[-1]))
        logits = torch.zeros(*idx.shape, VOCAB_SIZE)
        following = (idx + 1) % VOCAB_SIZE
        logits.scatter_(-1, following.unsqueeze(-1), 5.0)
        return logits


def make_session(**kwargs) -> tuple[ChatSession, PlusOneModel]:
    """Build a session whose replies are the literal ``"cd"`` unless overridden."""
    options = {"system": "be nice", "max_new_tokens": 4, "temperature": 0.0}
    options.update(kwargs)
    model = PlusOneModel()
    return ChatSession(model, StubTokenizer(), **options), model


# ---------------------------------------------------------------------------
# format_chat_prompt
# ---------------------------------------------------------------------------
def test_format_chat_prompt_renders_chatml_exactly() -> None:
    rendered = format_chat_prompt(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
        ],
        system="be nice",
    )
    assert rendered == (
        "<|im_start|>system\nbe nice<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\nyo<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_format_chat_prompt_without_system_keeps_only_messages() -> None:
    rendered = format_chat_prompt([{"role": "user", "content": "hi"}])
    assert rendered == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    assert "system" not in rendered


def test_format_chat_prompt_of_no_messages_is_just_the_assistant_header() -> None:
    assert format_chat_prompt([]) == "<|im_start|>assistant\n"


def test_format_chat_prompt_is_deterministic() -> None:
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    assert format_chat_prompt(messages, system="be nice") == format_chat_prompt(
        messages, system="be nice"
    )


@pytest.mark.parametrize(
    ("messages", "system"),
    [
        ([{"role": "robot", "content": "hi"}], None),
        ([{"role": "user"}], None),
        ([{"content": "hi"}], None),
        ([{"role": "user", "content": 7}], None),
        (["not a mapping"], None),
        ([], 7),
    ],
)
def test_format_chat_prompt_rejects_bad_input(messages: object, system: object) -> None:
    with pytest.raises(ValueError):
        format_chat_prompt(messages, system=system)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ChatSession
# ---------------------------------------------------------------------------
def test_send_returns_the_generated_text_and_stores_the_turn() -> None:
    session, _ = make_session()
    reply = session.send("hi")
    assert reply == "cd"
    assert session.history == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "cd"},
    ]


def test_send_stops_on_the_chat_marker_before_the_token_limit() -> None:
    session, model = make_session(max_new_tokens=6)
    reply = session.send("hi")
    assert reply == "cd"
    # "c", "d", one unknown id (decodes to nothing), then the marker id stops us.\n    assert len(model.input_widths) == 4


def test_max_new_tokens_is_a_hard_limit() -> None:
    session, model = make_session(max_new_tokens=1)
    assert session.send("hi") == "c"
    assert len(model.input_widths) == 1


def test_greedy_replies_are_reproducible() -> None:
    first, _ = make_session()
    second, _ = make_session()
    assert [first.send(text) for text in ("hi", "a", "b")] == [
        second.send(text) for text in ("hi", "a", "b")
    ]


def test_plain_list_tokenizer_is_accepted() -> None:
    model = PlusOneModel()
    session = ChatSession(
        model,
        StubTokenizer(plain_encode=True),
        system="be nice",
        max_new_tokens=4,
        temperature=0.0,
    )
    assert session.send("hi") == "cd"


def test_history_keeps_at_most_the_last_six_turns() -> None:
    session, _ = make_session()
    for turn in range(MAX_TURNS + 2):
        session.send(f"a{turn % 2}")
    assert len(session.history) == 2 * MAX_TURNS
    assert session.history[-2]["role"] == "user"
    assert session.history[-1]["role"] == "assistant"
    assert session.history[0] == {"role": "user", "content": "a0"}


def test_reset_forgets_turns_but_keeps_settings() -> None:
    session, _ = make_session()
    session.send("hi")
    session.reset()
    assert session.history == []
    assert session.system == "be nice"
    assert session.send("hi") == "cd"


def test_input_never_exceeds_the_reserved_context_window() -> None:
    model = PlusOneModel(context_length=12)
    session = ChatSession(model, StubTokenizer(), max_new_tokens=4, temperature=0.0)
    session.send("a" * 40)
    assert model.input_widths[0] == 12 - 4  # room for the reply is reserved first
    assert max(model.input_widths) <= 12


def test_model_without_context_length_is_not_truncated() -> None:
    model = PlusOneModel(context_length=None)
    tokenizer = StubTokenizer()
    session = ChatSession(model, tokenizer, max_new_tokens=2, temperature=0.0)
    assert session.send("a" * 40) == "cd"
    prompt = format_chat_prompt([{"role": "user", "content": "a" * 40}])
    assert model.input_widths[0] == len(tokenizer.encode(prompt).ids)  # type: ignore[union-attr]


@pytest.mark.parametrize("message", ["", "   ", 7, None])
def test_send_rejects_an_empty_or_non_string_message(message: object) -> None:
    session, _ = make_session()
    with pytest.raises(ValueError):
        session.send(message)  # type: ignore[arg-type]
    assert session.history == []


@pytest.mark.parametrize(
    "options",
    [
        {"max_new_tokens": 0},
        {"max_new_tokens": 2.5},
        {"temperature": -0.1},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"system": 7},
    ],
)
def test_constructor_rejects_bad_settings(options: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ChatSession(PlusOneModel(), StubTokenizer(), **options)  # type: ignore[arg-type]


def test_sampling_is_seeded_by_the_caller() -> None:
    torch.manual_seed(0)
    first, _ = make_session(temperature=0.7, top_p=1.0, max_new_tokens=4)
    sampled_first = first.send("hi")
    torch.manual_seed(0)
    second, _ = make_session(temperature=0.7, top_p=1.0, max_new_tokens=4)
    assert sampled_first == second.send("hi")


def test_importing_the_module_does_not_import_chainlit() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import from_scratch_lib.book2.chat; "
            "print('chainlit' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "False"

