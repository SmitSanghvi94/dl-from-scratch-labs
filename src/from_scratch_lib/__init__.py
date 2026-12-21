"""Reusable, tested components promoted out of the lesson notebooks.

Nothing here is written *before* the corresponding lesson exists.  Each lesson
builds its component inline, from scratch, with shape checks and a runnable
verification; only then is the clean final class/function promoted here so that
later chapters (and the pytest smoke tests) can import it without copy-paste.

Layout
------
``from_scratch_lib.book1``
    Book 1 -- *Build a Large Language Model (From Scratch)*
    (tokenizer, dataset, attention, gpt, training, lora, ...)

``from_scratch_lib.book2``
    Book 2 -- *Build a Reasoning Model (From Scratch)*
    (qwen3, kv_cache, generate, verifier, scaling, grpo, distill, ...)

Import rule for notebooks
-------------------------
The repository installs this package in editable mode (see the ``[build-system]``
and ``[tool.hatch.build.targets.wheel]`` sections of ``pyproject.toml``), so a
notebook only ever needs::

    from from_scratch_lib.book1.attention import CausalSelfAttention

No ``sys.path`` mutation, ever.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
