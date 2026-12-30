"""Shared runtime helpers imported by every notebook in this course.

The notebooks are executable lessons, not slide decks.  These five helpers keep
that promise portable: they locate the repository from *any* working directory,
put downloaded fixtures in one gitignored place, pick the best available device
(or let CI force CPU), seed every random number generator, and print tensor
metadata in one consistent format.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

__all__ = [
    "find_repo_root",
    "get_artifacts_dir",
    "get_device",
    "set_seed",
    "show_tensor",
]


def find_repo_root(start: Path | None = None) -> Path:
    """Return the closest ancestor of *start* that contains ``pyproject.toml``.

    Notebooks live several directories deep and are also executed from temporary
    working directories, so **never** rely on ``Path.cwd()`` alone.  Passing
    ``start`` is useful in tests and scripts that live outside the repo.

    Raises:
        FileNotFoundError: if no ancestor contains ``pyproject.toml``.
    """
    here = Path.cwd() if start is None else Path(start)
    here = here.expanduser().resolve()
    if here.is_file():
        here = here.parent
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find pyproject.toml above {here}. Run commands from inside the "
        "repository (the folder that contains pyproject.toml and books/)."
    )


def _artifacts_root() -> Path:
    """Return the directory that holds run artifacts.

    Inside a repo checkout this is ``<repo>/artifacts``. When the package is
    installed outside a checkout (Google Colab, Kaggle) there is no
    ``pyproject.toml`` above the working directory, so the session's writable
    working folder is used instead: ``/content/artifacts`` on Colab,
    ``/kaggle/working/artifacts`` on Kaggle, ``./artifacts`` elsewhere.
    """
    try:
        return find_repo_root() / "artifacts"
    except FileNotFoundError:
        pass
    if Path("/content").is_dir():
        return Path("/content/artifacts")
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/artifacts")
    return Path.cwd() / "artifacts"


def get_artifacts_dir(subdir: str | None = None) -> Path:
    """Create and return ``<artifacts>/[subdir]``.

    All datasets, tokenizer files, checkpoints, and scratch fixtures belong here:
    the folder is gitignored, so a notebook can download or synthesise freely
    without polluting the course's tracked files.
    """
    root = _artifacts_root()
    if subdir:
        root = root / subdir
    root.mkdir(parents=True, exist_ok=True)
    return root


def _accelerator_available(name: str, allow_mps: bool) -> bool:
    if name == "cuda":
        return bool(torch.cuda.is_available())
    if name == "mps":
        backend = getattr(torch.backends, "mps", None)
        return bool(allow_mps and backend is not None and backend.is_available())
    if name == "xpu":
        xpu = getattr(torch, "xpu", None)
        return bool(xpu is not None and xpu.is_available())
    return name == "cpu"


def get_device(prefer: str | None = None, allow_mps: bool = True) -> torch.device:
    """Return the device the notebook should use.

    Priority:
        1. ``LLM_LAB_DEVICE`` environment variable (``cpu``/``cuda``/``mps``/``xpu``),
           which lets parallel QA force CPU deterministically.
        2. ``prefer`` when it names an available device.
        3. ``cuda`` -> ``mps`` (unless ``allow_mps=False``) -> ``xpu`` -> ``cpu``.
    """
    candidates: list[str] = []
    env = os.environ.get("LLM_LAB_DEVICE", "").strip().lower()
    if env:
        candidates.append(env)
    if prefer is not None:
        candidates.append(str(prefer).strip().lower())

    for candidate in candidates:
        if candidate in {"cpu", "cuda", "mps", "xpu"} and _accelerator_available(
            candidate, allow_mps
        ):
            return torch.device(candidate)

    for candidate in ("cuda", "mps", "xpu"):
        if _accelerator_available(candidate, allow_mps):
            return torch.device(candidate)
    return torch.device("cpu")


def set_seed(seed: int = 123) -> None:
    """Seed Python, NumPy, PyTorch, and CUDA RNGs for reproducible lessons."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def show_tensor(name: str, t: torch.Tensor) -> None:
    """Print the three facts beginners must track: shape, dtype, device."""
    print(f"{name}: shape={tuple(t.shape)}, dtype={t.dtype}, device={t.device}")
