"""Smoke tests for the five runtime helpers in ``from_scratch_lib.common``."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from from_scratch_lib.common import (
    find_repo_root,
    get_artifacts_dir,
    get_device,
    set_seed,
    show_tensor,
)


def test_find_repo_root_from_nested_directory(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    nested = repo / "a" / "b" / "c"
    nested.mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.chdir(nested)
    assert find_repo_root() == repo.resolve()
    assert find_repo_root(nested) == repo.resolve()


def test_find_repo_root_raises_without_pyproject(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_repo_root(tmp_path)


def test_get_artifacts_dir_creates_subdirectory(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    out = get_artifacts_dir("fixtures/demo")
    assert out == tmp_path.resolve() / "artifacts" / "fixtures" / "demo"
    assert out.is_dir()


def test_get_device_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("LLM_LAB_DEVICE", "cpu")
    assert get_device(prefer="cuda") == torch.device("cpu")


def test_get_device_prefers_cpu() -> None:
    assert get_device(prefer="cpu") == torch.device("cpu")
    assert get_device(allow_mps=False).type in {"cuda", "xpu", "cpu"}


def test_set_seed_is_reproducible() -> None:
    set_seed(7)
    a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    set_seed(7)
    b = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert a == b


def test_show_tensor_format(capsys) -> None:
    show_tensor("x", torch.zeros(2, 3, dtype=torch.float32))
    out = capsys.readouterr().out.strip()
    assert out == "x: shape=(2, 3), dtype=torch.float32, device=cpu"
