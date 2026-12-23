"""Presentation-style visual helpers for the course notebooks.

The slide helpers use a Catppuccin-Mocha-inspired dark palette: a deep navy
canvas, softly tinted cards, and bright pastel accents.  Everything is
deterministic, offline, and uses only matplotlib (already a course dependency).
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, FancyBboxPatch

__all__ = [
    "apply_presentation_style",
    "show_lesson_slide",
    "show_mental_model",
    "show_notebook_roadmap",
]

# Catppuccin Mocha accents (bright pastels that glow on a dark surface).
PALETTE = [
    "#89b4fa",  # blue
    "#fab387",  # peach
    "#a6e3a1",  # green
    "#f38ba8",  # red / pink
    "#cba6f7",  # mauve
    "#94e2d5",  # teal
    "#f9e2af",  # yellow
    "#f5c2e7",  # pink
]

BG_DEEP = "#11111b"      # base canvas (Catppuccin crust)
BG_PANEL = "#181825"     # card surface (mantle)
INK = "#f5f5f7"          # primary light text
MUTED = "#a6adc8"        # secondary light text
DARK_INK = "#11111b"     # text on bright pastel chips / circles

# Rich two-stop headers for each module.
MODULE_ACCENTS = {
    "M1": ("#1e3a8a", "#3b82f6"),
    "M2": ("#4c1d95", "#8b5cf6"),
    "M3": ("#115e59", "#14b8a6"),
    "M4": ("#9f1239", "#f43f5e"),
    "M5": ("#92400e", "#f59e0b"),
    "M6": ("#312e81", "#6366f1"),
    "M7": ("#075985", "#0ea5e9"),
    "M8": ("#86198f", "#d946ef"),
    "M9": ("#9a3412", "#f97316"),
    "M10": ("#065f46", "#10b981"),
    "M11": ("#5b21b6", "#8b5cf6"),
}


def _blend(color: str, amount: float, base: str = BG_PANEL) -> str:
    """Mix a bright accent into the dark panel to make a tinted card fill."""
    r, g, b = to_rgb(color)
    br, bg, bb = to_rgb(base)
    mixed = (
        br + (r - br) * amount,
        bg + (g - bg) * amount,
        bb + (b - bb) * amount,
    )
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in mixed)


def apply_presentation_style() -> None:
    """Give later content plots a bright, consistent, presentation-ready look.

    Plot areas stay light so heatmap annotations and explicit black/white
    labels written by earlier lessons remain readable; the slide helpers
    themselves use the dark Catppuccin palette.
    """
    plt.rcParams.update(
        {
            "figure.facecolor": "#fffdf8",
            "figure.edgecolor": "#fffdf8",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.labelcolor": "#0f172a",
            "axes.titlecolor": "#0f172a",
            "axes.titleweight": "bold",
            "axes.titlesize": 12.5,
            "axes.labelsize": 10,
            "axes.prop_cycle": cycler(
                color=[
                    "#2563eb",
                    "#f97316",
                    "#10b981",
                    "#e11d48",
                    "#8b5cf6",
                    "#0891b2",
                    "#f59e0b",
                    "#ec4899",
                ]
            ),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#cbd5e1",
            "grid.alpha": 0.45,
            "grid.linewidth": 0.7,
            "text.color": "#0f172a",
            "font.size": 10,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cbd5e1",
            "legend.fontsize": 8.5,
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 2.1,
            "patch.linewidth": 1.0,
            "image.cmap": "viridis",
            "savefig.facecolor": "#fffdf8",
        }
    )


def _accent(module: str) -> tuple[str, str]:
    key = (module or "").strip().upper()
    return MODULE_ACCENTS.get(key, ("#1e3a8a", "#3b82f6"))


def _clean(text: str) -> str:
    return (
        text.replace("`", "")
        .replace("**", "")
        .replace("$", "")
        .replace("\\", "")
        .strip()
    )


def _canvas(figsize: tuple[float, float]):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.set_facecolor(BG_DEEP)
    return fig, ax


def _gradient_header(ax, bottom: float, c1: str, c2: str) -> None:
    import numpy as np

    gradient = np.linspace(0.0, 1.0, 256).reshape(1, -1)
    cmap = LinearSegmentedColormap.from_list("lesson_header", [c1, c2])
    ax.imshow(
        gradient,
        extent=[0, 100, bottom, 100],
        aspect="auto",
        origin="lower",
        cmap=cmap,
        interpolation="bicubic",
        zorder=0,
    )


def _badge(ax, x: float, y: float, text: str, size: float = 8.5) -> None:
    ax.text(
        x,
        y,
        text,
        color="white",
        fontsize=size,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=5,
        bbox=dict(
            boxstyle="round,pad=0.35,rounding_size=0.8",
            facecolor="#0b1020",
            edgecolor="none",
            alpha=0.38,
        ),
    )


def _chip(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    number: int,
    label: str,
    color: str,
    fontsize: float = 8.6,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=1.6",
        facecolor=_blend(color, 0.18, BG_PANEL),
        edgecolor=color,
        linewidth=1.35,
        zorder=2,
    )
    ax.add_patch(box)
    radius = min(h * 0.29, 4.7)
    cx = x + radius + 2.0
    cy = y + h / 2.0
    ax.add_patch(
        Circle((cx, cy), radius, facecolor=color, edgecolor="white", lw=1.2, zorder=4)
    )
    ax.text(
        cx,
        cy,
        str(number),
        color=DARK_INK,
        fontsize=fontsize,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    text = textwrap.fill(_clean(label), width=28 if w < 35 else 36)
    ax.text(
        cx + radius + 2.2,
        cy,
        text,
        color=INK,
        fontsize=fontsize,
        va="center",
        ha="left",
        linespacing=1.12,
        zorder=5,
    )


def _lay_out_chips(ax, sections: list[str], top: float = 47.0, bottom: float = 3.0) -> None:
    items = [_clean(s) for s in sections if _clean(s)]
    if not items:
        items = ["Intuition", "Experiment", "Walkthrough"]
    if len(items) > 6:
        hidden = len(items) - 5
        items = items[:5] + [f"+ {hidden} more steps"]
    count = len(items)
    if count <= 3:
        cols, rows = count, 1
    elif count == 4:
        cols, rows = 2, 2
    else:
        cols, rows = 3, 2

    left, right = 3.2, 96.8
    gap_x = 2.0
    gap_y = 4.0
    cell_w = (right - left - gap_x * (cols - 1)) / cols
    cell_h = (top - bottom - gap_y * (rows - 1)) / rows
    for idx, label in enumerate(items):
        row = idx // cols
        col = idx % cols
        x = left + col * (cell_w + gap_x)
        y = top - (row + 1) * cell_h - row * gap_y
        _chip(
            ax,
            x,
            y,
            cell_w,
            cell_h,
            idx + 1,
            label,
            PALETTE[idx % len(PALETTE)],
            fontsize=8.5 if cell_w < 34 else 9.2,
        )


def show_notebook_roadmap(
    title: str,
    module: str,
    lessons: list[tuple[str, str]],
) -> None:
    """Render a dark, colourful tile map of every lesson in a notebook."""
    c1, c2 = _accent(module)
    fig, ax = _canvas((11.6, 3.25))
    ax.add_patch(plt.Rectangle((0, 0), 100, 100, facecolor=BG_DEEP, edgecolor="none", zorder=0))
    _gradient_header(ax, 54, c1, c2)

    _badge(ax, 3.2, 91, f"{module}  ·  VISUAL ROADMAP")
    wrapped = textwrap.fill(_clean(title), width=53)
    ax.text(
        3.2,
        70.5 if "\n" in wrapped else 73,
        wrapped,
        color="white",
        fontsize=17,
        fontweight="bold",
        va="center",
        ha="left",
        linespacing=1.1,
        zorder=5,
    )
    ax.add_patch(Circle((92.5, 75), 11.8, facecolor="#0b1020", edgecolor="none", alpha=0.36, zorder=1))
    ax.add_patch(Circle((92.5, 75), 7.3, facecolor=c2, edgecolor="white", lw=1.2, alpha=0.9, zorder=2))
    ax.text(
        92.5,
        75,
        f"{len(lessons)}",
        color="white",
        fontsize=24,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        92.5,
        63.5,
        "lessons",
        color="#e6e9f5",
        fontsize=8.5,
        ha="center",
        va="center",
        alpha=0.95,
        zorder=5,
    )

    count = max(1, len(lessons))
    left, right = 3.0, 97.0
    gap = 1.8
    cell_w = (right - left - gap * (count - 1)) / count
    y0, h = 8.0, 37.0
    for idx, (number, lesson_title) in enumerate(lessons):
        x = left + idx * (cell_w + gap)
        color = PALETTE[idx % len(PALETTE)]
        ax.add_patch(
            FancyBboxPatch(
                (x, y0),
                cell_w,
                h,
                boxstyle="round,pad=0.02,rounding_size=2.0",
                facecolor=_blend(color, 0.16, BG_PANEL),
                edgecolor=color,
                linewidth=1.4,
                zorder=2,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (x, y0 + h - 4.0),
                cell_w,
                4.0,
                boxstyle="round,pad=0.0,rounding_size=1.0",
                facecolor=color,
                edgecolor="none",
                zorder=3,
            )
        )
        ax.text(
            x + 2.2,
            y0 + h - 2.0,
            f"LESSON {number}",
            color=DARK_INK,
            fontsize=7.3,
            fontweight="bold",
            va="center",
            ha="left",
            zorder=5,
        )
        ax.text(
            x + 2.2,
            y0 + h - 10.0,
            textwrap.fill(_clean(lesson_title), width=26 if count >= 4 else 23),
            color=INK,
            fontsize=8.6 if count >= 5 else 9.6,
            fontweight="bold",
            va="top",
            ha="left",
            linespacing=1.15,
            zorder=5,
        )
        if idx < len(lessons) - 1:
            ax.text(
                x + cell_w + gap / 2,
                y0 + h / 2,
                "→",
                color=MUTED,
                fontsize=12,
                ha="center",
                va="center",
                zorder=6,
            )

    fig.set_facecolor(BG_DEEP)
    plt.show()
    plt.close(fig)


def show_mental_model(
    title: str,
    module: str,
    steps: list[str],
) -> None:
    """Render a dark horizontal mental-model pipeline for a whole module."""
    c1, c2 = _accent(module)
    fig, ax = _canvas((11.6, 3.25))
    ax.add_patch(plt.Rectangle((0, 0), 100, 100, facecolor=BG_DEEP, edgecolor="none", zorder=0))
    _gradient_header(ax, 55, c1, c2)

    _badge(ax, 3.2, 91, f"{module}  ·  MODULE MENTAL MODEL")
    wrapped = textwrap.fill(_clean(title), width=56)
    ax.text(
        3.2,
        72 if "\n" in wrapped else 74,
        wrapped,
        color="white",
        fontsize=16.5,
        fontweight="bold",
        va="center",
        ha="left",
        linespacing=1.1,
        zorder=5,
    )
    ax.add_patch(Circle((92.5, 77), 11.5, facecolor="#0b1020", edgecolor="none", alpha=0.36, zorder=1))
    ax.add_patch(Circle((92.5, 77), 7.2, facecolor=c2, edgecolor="white", lw=1.2, alpha=0.9, zorder=2))
    ax.text(
        92.5,
        77,
        module.replace("M", ""),
        color="white",
        fontsize=22,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(92.5, 65.0, "module", color="#e6e9f5", fontsize=8, ha="center", va="center", zorder=5)

    items = [_clean(s) for s in steps if _clean(s)]
    if not items:
        return
    count = len(items)
    left, right = 3.2, 96.8
    gap = 1.4
    cell_w = (right - left - gap * (count - 1)) / count
    line_y = 24.0
    ax.plot([left, right], [line_y, line_y], color=MUTED, lw=2.0, alpha=0.65, zorder=1)
    ax.annotate(
        "",
        xy=(right, line_y),
        xytext=(right - 4, line_y),
        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=2.0),
        zorder=2,
    )
    for idx, label in enumerate(items):
        x = left + idx * (cell_w + gap)
        color = PALETTE[idx % len(PALETTE)]
        ax.add_patch(
            FancyBboxPatch(
                (x, line_y + 4.5),
                cell_w,
                19.0,
                boxstyle="round,pad=0.02,rounding_size=1.6",
                facecolor=_blend(color, 0.17, BG_PANEL),
                edgecolor=color,
                lw=1.35,
                zorder=2,
            )
        )
        ax.text(
            x + cell_w / 2,
            line_y + 20.0,
            textwrap.fill(label, width=max(12, int(cell_w * 1.25))),
            color=INK,
            fontsize=8.1 if count >= 6 else 8.8,
            fontweight="bold",
            ha="center",
            va="top",
            linespacing=1.12,
            zorder=5,
        )
        cx = x + cell_w / 2
        ax.scatter([cx], [line_y], s=360, color=color, edgecolors="white", linewidths=1.3, zorder=4)
        ax.text(cx, line_y, str(idx + 1), color=DARK_INK, fontsize=8.5, fontweight="bold",
                ha="center", va="center", zorder=5)
    fig.set_facecolor(BG_DEEP)
    plt.show()
    plt.close(fig)


def show_lesson_slide(
    number: str,
    title: str,
    sections: list[str],
    module: str = "",
) -> None:
    """Render a dark, presentation-style lesson opener with a section map."""
    c1, c2 = _accent(module)
    fig, ax = _canvas((11.6, 2.95))
    ax.add_patch(plt.Rectangle((0, 0), 100, 100, facecolor=BG_DEEP, edgecolor="none", zorder=0))
    _gradient_header(ax, 56, c1, c2)

    badge = f"{module}  ·  LESSON {number}" if module else f"LESSON {number}"
    _badge(ax, 3.2, 91, badge)
    wrapped = textwrap.fill(_clean(title), width=60)
    ax.text(
        3.2,
        72.5 if "\n" in wrapped else 74.5,
        wrapped,
        color="white",
        fontsize=16.5,
        fontweight="bold",
        va="center",
        ha="left",
        linespacing=1.1,
        zorder=5,
    )
    ax.add_patch(Circle((92.5, 77), 11.5, facecolor="#0b1020", edgecolor="none", alpha=0.36, zorder=1))
    ax.add_patch(Circle((92.5, 77), 7.2, facecolor=c2, edgecolor="white", lw=1.2, alpha=0.9, zorder=2))
    ax.text(
        92.5,
        77,
        number,
        color="white",
        fontsize=20 if len(number) <= 4 else 16,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        3.2,
        48.5,
        "WHAT THIS LESSON COVERS",
        color=PALETTE[0],
        fontsize=7.6,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )
    _lay_out_chips(ax, sections, top=43.0, bottom=3.5)
    fig.set_facecolor(BG_DEEP)
    plt.show()
    plt.close(fig)
