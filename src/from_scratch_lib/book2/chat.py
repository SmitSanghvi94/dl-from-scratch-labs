"""Chat plumbing for the deployment capstone (M10.3: Chat Interface and Capstone).

The lesson notebook ``10_deployment/m10_03_chat_capstone.ipynb`` builds both
pieces inline, one measured step at a time, before importing this cleaned-up
copy.  ``INTERFACES.md`` fixes the public surface: ``format_chat_prompt`` renders
a deterministic ChatML transcript, and ``ChatSession`` turns a model plus a
tokenizer into an object that can be asked one message at a time and remembers
the recent conversation.

Design notes
------------
* **The transport is not the conversation.**  A browser front end (Chainlit,
  Gradio, a web socket) only needs to move strings in and strings out; the model
  call, the prompt format, the sampling, and the history window all live in
  ``ChatSession``.  Keeping the two apart is what makes the chat logic testable
  without starting a server, and it is why this module never imports
  ``chainlit``: importing the module must stay cheap for anybody who only wants
  the formatting helper.
* **One serialized prompt, no hidden template.**  ``format_chat_prompt`` turns a
  list of ``{"role": ..., "content": ...}`` mappings into the ChatML text the
  Qwen3 checkpoints were trained on, always closing with an open
  ``<|im_start|>assistant`` header so the model has somewhere to continue.
  Every message becomes exactly ``<|im_start|>{role}\\n{content}<|im_end|>\\n``;
  the function is pure, so the same list always renders byte for byte the same
  string.
* **History is a window, not a log.**  ``ChatSession`` keeps at most
  ``MAX_TURNS`` turns, where one turn is a user message together with the
  assistant reply it produced, so at most ``2 * MAX_TURNS`` messages are ever
  re-sent to the model.  The system prompt is stored separately and is never
  dropped, because it is a setting rather than something the user said.
* **Room for the answer is reserved before the prompt is shortened.**  A decoder
  needs ``max_new_tokens`` free slots at the end of the context window, so a
  long conversation is left-truncated to ``context_length - max_new_tokens``
  tokens.  Truncating to the full context length instead would let the model
  overflow the window on its very first generated token.
* **Generation stops on the chat marker.**  ``send`` halts at ``<|im_end|>`` or
  the end-of-text token whenever the tokenizer can name those ids, which is what
  keeps a single reply from bleeding into the next turn of the training data.
* **Greedy is reproducible, sampling is not.**  ``temperature=0`` delegates to
  the argmax in :func:`from_scratch_lib.book2.sampling.sample_next_token`, so two
  sessions with the same weights say exactly the same thing.  With a positive
  temperature the draw depends on the global PyTorch RNG, so seed it yourself.

The module is verified against the notebook's inline implementation on the same
seeded conversation by the notebook's final library-check cell.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from from_scratch_lib.book2.sampling import sample_next_token

__all__ = ["MAX_TURNS", "ChatSession", "format_chat_prompt"]

#: ChatML marker that opens one message.
START = "<|im_start|>"
#: ChatML marker that closes one message.
END = "<|im_end|>"
#: Roles a chat message may carry.  ``assistant`` only ever appears as history.
ROLES = ("system", "user", "assistant")
#: Turns kept by :class:`ChatSession`; one turn is a user message plus its reply.
MAX_TURNS = 6
#: Ids that end a reply, tried in this order.
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def _check_number(value: object, name: str, *, minimum: float, strict: bool) -> float:
    """Return *value* as a float, rejecting booleans and out-of-range numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    too_small = number <= minimum if strict else number < minimum
    if too_small:
        bound = ">" if strict else ">="
        raise ValueError(f"{name} must be {bound} {minimum}, got {number}")
    return number


def _check_positive_int(value: object, name: str) -> int:
    """Return *value* as an int, requiring a positive, non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def format_chat_prompt(messages: Sequence[Mapping[str, str]], system: str | None = None) -> str:
    """Render ``messages`` as the ChatML text a Qwen3 checkpoint expects.

    Args:
        messages: Sequence of mappings with a ``"role"`` (one of ``"system"``,
            ``"user"``, ``"assistant"``) and a string ``"content"``.
        system: Optional system prompt, inserted as the first block even when it
            is not present in ``messages``.

    Returns:
        The rendered transcript, ending with the open ``<|im_start|>assistant``
        header that invites the model to answer.

    Raises:
        ValueError: If ``system`` is neither ``None`` nor a string, a message is
            not a mapping, a role is unknown, or content is not a string.
    """
    if system is not None and not isinstance(system, str):
        raise ValueError(f"system must be a string or None, got {type(system).__name__}")

    parts: list[str] = []
    if system is not None:
        parts.append(f"{START}system\n{system}{END}\n")

    for position, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError(
                f"message {position} must be a mapping, got {type(message).__name__}"
            )
        role = message.get("role")
        if role not in ROLES:
            raise ValueError(f"message {position} role must be one of {ROLES}, got {role!r}")
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(
                f"message {position} content must be a string, got {type(content).__name__}"
            )
        parts.append(f"{START}{role}\n{content}{END}\n")

    parts.append(f"{START}assistant\n")
    return "".join(parts)


def _encode(tokenizer: object, text: str) -> list[int]:
    """Tokenize *text* through either a simple or a ``tokenizers`` tokenizer."""
    encoding = tokenizer.encode(text)  # type: ignore[attr-defined]
    if isinstance(encoding, (list, tuple)):
        return [int(token) for token in encoding]
    return [int(token) for token in encoding.ids]


def _special_id(tokenizer: object, token: str) -> int | None:
    """Return the id registered for *token*, or ``None`` when the tokenizer has none."""
    getter = getattr(tokenizer, "token_to_id", None)
    if getter is None:
        return None
    try:
        token_id = getter(token)
    except (KeyError, ValueError):
        return None
    return None if token_id is None else int(token_id)


class ChatSession:
    """A single-user conversation with a decoder-only language model.

    Args:
        model: Callable taking ``(B, T)`` int64 ids and returning ``(B, T, V)``
            logits.  When it exposes a ``context_length`` attribute, long
            histories are shortened to fit it.
        tokenizer: Object with ``encode(str)`` (returning a list of ids or an
            object with ``.ids``) and ``decode(ids)``.
        system: Optional system prompt prepended to every rendered prompt.
        max_new_tokens: Upper bound on the length of one reply.
        temperature: ``0`` means greedy decoding; larger values explore more.
        top_p: Nucleus cut-off used when ``temperature > 0``.
        device: Device that the id tensors are created on.

    Attributes:
        history: The stored messages, oldest first, excluding the system prompt.
        system: The system prompt this session was created with.

    Raises:
        ValueError: For an invalid prompt/limit/sampling value or a non-string
            system prompt.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        system: str | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        device: Any = "cpu",
    ) -> None:
        if system is not None and not isinstance(system, str):
            raise ValueError(f"system must be a string or None, got {type(system).__name__}")
        self.model = model
        self.tokenizer = tokenizer
        self.system = system
        self.max_new_tokens = _check_positive_int(max_new_tokens, "max_new_tokens")
        self.temperature = _check_number(
            temperature, "temperature", minimum=0.0, strict=False
        )
        self.top_p = _check_number(top_p, "top_p", minimum=0.0, strict=True)
        if self.top_p > 1.0:
            raise ValueError(f"top_p must be <= 1.0, got {self.top_p}")
        self.device = device
        self.history: list[dict[str, str]] = []
        self.reset()

    def reset(self) -> None:
        """Forget every stored turn, keeping the system prompt and settings."""
        self.history = []

    def send(self, message: str) -> str:
        """Append ``message``, generate one reply, store both, and return the reply.

        Args:
            message: The user's text.  It must contain at least one non-space
                character.

        Returns:
            The decoded assistant reply, without its trailing chat marker.

        Raises:
            ValueError: If ``message`` is not a non-empty string.
        """
        if not isinstance(message, str):
            raise ValueError(f"message must be a string, got {type(message).__name__}")
        if not message.strip():
            raise ValueError("message must contain at least one non-space character")

        self.history.append({"role": "user", "content": message})
        prompt = format_chat_prompt(self.history, self.system)
        token_ids = _encode(self.tokenizer, prompt)
        token_ids = self._shorten(token_ids)
        reply_ids = self._generate(token_ids)
        reply = self.tokenizer.decode(reply_ids)
        self.history.append({"role": "assistant", "content": reply})
        self._drop_old_turns()
        return reply

    # -- internals ---------------------------------------------------------
    def _context_length(self) -> int | None:
        """Return the model's context width when it advertises one."""
        width = getattr(self.model, "context_length", None)
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            return None
        return width

    def _shorten(self, token_ids: list[int]) -> list[int]:
        """Left-truncate ``token_ids`` so the reply still fits in the context."""
        width = self._context_length()
        if width is None:
            return token_ids
        keep = max(1, width - self.max_new_tokens)
        if len(token_ids) > keep:
            return token_ids[-keep:]
        return token_ids

    def _drop_old_turns(self) -> None:
        """Keep at most ``MAX_TURNS`` user/assistant exchanges."""
        limit = 2 * MAX_TURNS
        if len(self.history) > limit:
            del self.history[: len(self.history) - limit]

    @torch.no_grad()
    def _generate(self, token_ids: list[int]) -> list[int]:
        """Decode at most ``max_new_tokens`` ids after the prompt, stopping at an end id."""
        stop_ids = {_special_id(self.tokenizer, token) for token in STOP_TOKENS}
        stop_ids.discard(None)
        width = self._context_length()
        window = list(token_ids if width is None else token_ids[-width:])
        generated: list[int] = []

        for _ in range(self.max_new_tokens):
            inputs = torch.tensor([window], dtype=torch.long, device=self.device)
            logits = self.model(inputs)
            next_token = sample_next_token(
                logits[:, -1, :], temperature=self.temperature, top_p=self.top_p
            )
            token_id = int(next_token.item())
            if token_id in stop_ids:
                break
            generated.append(token_id)
            window.append(token_id)
            if width is not None and len(window) > width:
                del window[0]

        return generated
