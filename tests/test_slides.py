"""Smoke tests for the offline dark-mode presentation helpers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from from_scratch_lib import slides


def _capture(monkeypatch):
    shown = []
    closed = []
    original_close = plt.close
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))

    def fake_close(fig=None):
        closed.append(fig)
        original_close(fig)

    monkeypatch.setattr(plt, "close", fake_close)
    return shown, closed


def test_roadmap_and_lesson_slide_build_and_close(monkeypatch) -> None:
    shown, closed = _capture(monkeypatch)
    slides.show_notebook_roadmap(
        "M1.1 A Single Neuron That Classifies",
        "M1",
        [
            ("1.0", "Tensors, computation graphs, and gradients"),
            ("1.1", "A neuron as a weighted vote"),
        ],
    )
    slides.show_lesson_slide(
        "1.0",
        "Tensors, computation graphs, and gradients",
        ["Tensor axes", "Computation graphs", "Gradients"],
        "M1",
    )
    slides.show_mental_model(
        "Learning from data",
        "M1",
        ["Tensors", "Neuron", "Loss", "Prediction"],
    )
    assert len(shown) == 3
    assert len(closed) == 3
    assert plt.get_fignums() == []


def test_style_uses_dark_slide_canvas() -> None:
    assert slides.BG_DEEP == "#11111b"
    assert slides.BG_PANEL == "#181825"
    assert "#89b4fa" in slides.PALETTE
