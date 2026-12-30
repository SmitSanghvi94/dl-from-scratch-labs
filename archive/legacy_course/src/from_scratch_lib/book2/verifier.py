"""Verify free-form math answers (M9.3: Building a Math Verifier).

The course notebook builds this pipeline inline, one step at a time; this module
is the cleaned-up, typed version of exactly the same logic:

1. ``extract_boxed`` finds the last balanced ``\\boxed{...}`` in a completion.
2. ``normalize_answer`` rewrites LaTeX formatting into a calculator-style string.
3. ``MathVerifier`` decides mathematical equivalence with SymPy and never raises
   on garbage input; every parse is bounded by ``timeout_s``.

The public surface is fixed by ``INTERFACES.md``.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from tokenize import TokenError

import sympy
from sympy.core.sympify import SympifyError
from sympy.parsing import sympy_parser as spp
from sympy.polys.polyerrors import PolynomialError

__all__ = ["extract_boxed", "normalize_answer", "MathVerifier"]

_BOXED = "\\boxed"

RE_NUMBER = re.compile(r"-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
RE_SPECIAL = re.compile(r"<\|[^>]+?\|>")

LATEX_FIXES: tuple[tuple[str, str], ...] = (
    (r"\\left\s*", ""),
    (r"\\right\s*", ""),
    (r"\\,|\\!|\\;|\\:", ""),
    (r"\\cdot", "*"),
    (r"\\dfrac", r"\\frac"),
    (r"\\tfrac", r"\\frac"),
)

SUPERSCRIPTS: dict[str, str] = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
}

_PARSE_ERRORS = (
    SympifyError,
    SyntaxError,
    TypeError,
    AttributeError,
    IndexError,
    TokenError,
    ValueError,
    PolynomialError,
)


def extract_boxed(text: str) -> str | None:
    """Return the content of the last balanced ``\\boxed{...}``, else ``None``.

    Brace counting makes nested LaTeX such as ``\\boxed{\\frac{1}{2}}`` work,
    which a non-greedy regex ``\\boxed\\{(.*?)\\}`` would truncate.  ``None`` or
    empty input is tolerated and reported as ``None`` rather than raised.
    """
    if not text or not isinstance(text, str):
        return None
    start = text.rfind(_BOXED)
    if start == -1:
        return None
    idx = start + len(_BOXED)
    while idx < len(text) and text[idx].isspace():
        idx += 1
    if idx >= len(text) or text[idx] != "{":
        return None
    idx += 1
    begin, depth = idx, 1
    while idx < len(text) and depth > 0:
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
        idx += 1
    if depth != 0:
        return None
    return text[begin : idx - 1]


def _superscripts_to_power(match: re.Match[str]) -> str:
    base = match.group(1)
    exponent = "".join(SUPERSCRIPTS[ch] for ch in match.group(2))
    return f"{base}**{exponent}"


def normalize_answer(text: str) -> str:
    """Rewrite a raw answer into a lower-case, LaTeX-free comparison string."""
    if not text:
        return ""
    text = RE_SPECIAL.sub("", text).strip()
    text = re.sub(r"^\s*[A-Za-z]\.\s+", "", text)
    text = re.sub(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ|°", "", text)
    text = re.sub(r"^\\text\{(?P<x>.+?)\}$", r"\g<x>", text)
    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", text)
    for pattern, replacement in LATEX_FIXES:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"([0-9A-Za-z\)\]\}])([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", _superscripts_to_power, text)
    text = "".join(SUPERSCRIPTS.get(ch, ch) for ch in text)
    text = text.replace("\\%", "%").replace("$", "").replace("%", "")
    text = re.sub(r"\\sqrt\s*\{([^}]*)\}", r"sqrt(\1)", text)
    text = re.sub(r"\\sqrt\s+([^\\\s{}]+)", r"sqrt(\1)", text)
    text = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\frac\s+([^\s{}]+)\s+([^\s{}]+)", r"(\1)/(\2)", text)
    text = text.replace("^", "**")
    text = re.sub(r"(?<=\d)\s+(\d+/\d+)", r"+\1", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(\D|$))", "", text)
    return text.replace("{", "").replace("}", "").strip().lower()


def _extract_candidate(text: str) -> str:
    """Boxed answer first, then the last number, then the whole text."""
    if not text:
        return ""
    boxed = extract_boxed(text.strip())
    if boxed:
        return boxed.strip().strip("$ ")
    numbers = RE_NUMBER.findall(text)
    if numbers:
        return numbers[-1]
    return text


def _split_into_parts(text: str) -> list[str]:
    """Split ``"(a, b)"`` / ``"[a, b]"`` into parts; other strings stay whole."""
    if not text:
        return []
    if len(text) >= 2 and text[0] in "([" and text[-1] in ")]" and "," in text[1:-1]:
        parts = [part.strip() for part in text[1:-1].split(",")]
        if all(parts):
            return parts
    return [text]


def _parse(expr: str | None) -> object | None:
    """Parse a normalized expression with SymPy; ``None`` when it cannot."""
    if not expr or len(expr) > 2000:
        return None
    try:
        return spp.parse_expr(
            expr,
            transformations=(
                *spp.standard_transformations,
                spp.implicit_multiplication_application,
            ),
            evaluate=True,
        )
    except _PARSE_ERRORS:
        return None


def _equality_check(ground_truth: str, predicted: str) -> bool:
    if ground_truth == predicted:
        return True
    left, right = _parse(ground_truth), _parse(predicted)
    if left is None or right is None:
        return False
    try:
        return bool(sympy.simplify(left - right) == 0)
    except (SympifyError, TypeError):
        return False


def _grade(pred_text: str, gt_text: str) -> bool:
    """Grade one prediction against the reference answer (tuple aware)."""
    if not pred_text or not gt_text:
        return False
    predicted = extract_boxed(pred_text) or pred_text
    reference = extract_boxed(gt_text) or gt_text
    gt_parts = _split_into_parts(normalize_answer(reference))
    pred_parts = _split_into_parts(normalize_answer(predicted))
    if not gt_parts or not pred_parts or len(gt_parts) != len(pred_parts):
        return False
    return all(
        _equality_check(gt, pred)
        for gt, pred in zip(gt_parts, pred_parts, strict=False)
    )


def _canonicalize(normalized: str) -> str | None:
    parts = _split_into_parts(normalized)
    rendered: list[str] = []
    for part in parts:
        expr = _parse(part)
        if expr is None:
            return None
        rendered.append(sympy.sstr(expr))
    return ",".join(rendered)


def _run_bounded[T](fn: Callable[[], T], timeout_s: float, default: T) -> T:
    """Run ``fn`` on a daemon thread; return ``default`` if it overruns."""
    box: dict[str, T] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except Exception:  # noqa: BLE001 - verification must never crash the caller
            box["value"] = default

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        return default
    return box.get("value", default)


class MathVerifier:
    """Grade math answers by extraction, normalization, and SymPy equivalence."""

    def __init__(self, timeout_s: float = 2.0) -> None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise ValueError(f"timeout_s must be a positive number, got {timeout_s!r}")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be a positive number, got {timeout_s!r}")
        self.timeout_s = float(timeout_s)

    def canonical(self, text: str) -> str | None:
        """Return a SymPy-canonical string for ``text``, or ``None`` if unparseable.

        Two equal canonical strings are sufficient (not necessary) for
        equivalence, because ``0.5`` and ``1/2`` canonicalize differently.
        """
        if not text or not isinstance(text, str):
            return None
        candidate = _extract_candidate(text)
        if not candidate:
            return None
        normalized = normalize_answer(candidate)
        return _run_bounded(lambda: _canonicalize(normalized), self.timeout_s, None)

    def verify(self, predicted: str, reference: str) -> bool:
        """Return ``True`` iff ``predicted`` is mathematically equivalent.

        Never raises on malformed input and returns ``False`` if grading exceeds
        ``timeout_s`` seconds.
        """
        if not predicted or not reference:
            return False
        return bool(
            _run_bounded(lambda: _grade(predicted, reference), self.timeout_s, False)
        )
