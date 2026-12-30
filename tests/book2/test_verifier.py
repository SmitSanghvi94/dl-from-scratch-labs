"""CPU smoke test for ``from_scratch_lib.book2.verifier`` (M9.3)."""

from __future__ import annotations

import time

import pytest

from from_scratch_lib.book2.verifier import (
    MathVerifier,
    extract_boxed,
    normalize_answer,
)


def test_extract_boxed_takes_the_last_balanced_group() -> None:
    text = r"first \boxed{1} and finally \boxed{\dfrac{14}{3}}"
    assert extract_boxed(text) == r"\dfrac{14}{3}"


def test_extract_boxed_missing_or_malformed() -> None:
    assert extract_boxed("the answer is 14/3") is None
    assert extract_boxed("") is None
    assert extract_boxed(None) is None
    assert extract_boxed(r"\boxed{\frac{1}{2}") is None
    assert extract_boxed(r"\boxed 14") is None


def test_extract_boxed_skips_whitespace_after_command() -> None:
    assert extract_boxed(r"\boxed    { 14/3 }") == " 14/3 "


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\dfrac{14}{3}", "(14)/(3)"),
        (r"\text{\[\frac{14}{3}\]}", "(14)/(3)"),
        (r"90^\circ", "90"),
        ("2²", "2**2"),
        ("1,234/2", "1234/2"),
        ("", ""),
    ],
)
def test_normalize_answer_strips_latex(raw: str, expected: str) -> None:
    assert normalize_answer(raw) == expected


def test_verify_accepts_mathematically_equal_answers() -> None:
    verifier = MathVerifier()
    assert verifier.verify(r"\boxed{\dfrac{14}{3}}", "14/3")
    assert verifier.verify("28/6", "14/3")
    assert verifier.verify("0.5", "1/2")
    assert verifier.verify(r"(14/3, 2/3)", "(14/3, 4/6)")
    assert verifier.verify(r"\text{2/3}", "2/3")
    assert verifier.verify(r"\frac{\sqrt{8}}{2}", "sqrt(2)")


def test_verify_rejects_different_answers() -> None:
    verifier = MathVerifier()
    assert not verifier.verify("14/3", "15/3")
    assert not verifier.verify("0.3333333333", "1/3")
    assert not verifier.verify("(1, 2, 3)", "(1, 2)")
    assert not verifier.verify("(2, 1)", "(1, 2)")
    assert not verifier.verify("50%", "1/2")


def test_verify_never_raises_on_garbage() -> None:
    verifier = MathVerifier()
    assert verifier.verify("???", "1/2") is False
    assert verifier.verify(None, "1/2") is False
    assert verifier.canonical("") is None
    assert verifier.canonical(None) is None
    assert verifier.canonical("???") is None


def test_canonical_forms_are_stable() -> None:
    verifier = MathVerifier()
    assert verifier.canonical(r"\boxed{\dfrac{14}{3}}") == "14/3"
    assert verifier.canonical("28/6") == "14/3"
    assert verifier.canonical(r"\boxed{\sqrt{2}}") == "sqrt(2)"


def test_determinism_on_repeated_calls() -> None:
    verifier = MathVerifier()
    results = {verifier.verify("28/6", "14/3") for _ in range(3)}
    assert results == {True}


def test_timeout_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    from from_scratch_lib.book2 import verifier as verifier_module

    def slow_parse(expr: str | None) -> object | None:
        time.sleep(0.30)
        return None

    monkeypatch.setattr(verifier_module, "_parse", slow_parse)
    slow = MathVerifier(timeout_s=0.05)
    started = time.perf_counter()
    assert slow.verify("1 + 1", "2") is False
    assert time.perf_counter() - started < 0.30
    assert slow.canonical("1 + 1") is None


@pytest.mark.parametrize("bad_timeout", [0, -1.0, "2", True])
def test_invalid_timeout_raises_value_error(bad_timeout: object) -> None:
    with pytest.raises(ValueError):
        MathVerifier(timeout_s=bad_timeout)  # type: ignore[arg-type]
